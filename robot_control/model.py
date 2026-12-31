"""Cerebellar control model: one network, shared trunk, two heads.

Architecture (NOT a language Transformer):
  input (B, T, 89) -> input projection -> N recurrent blocks ->
  state projection (256-dim recurrent cerebellar state) -> state GRU ->
  [inverse head -> 27 bounded control corrections,
   forward head (state + actually-issued action) -> 39 predicted
   next-tick state values]

Each trunk block is a GRU (recurrent / state-space trunk) + residual
SiLU MLP, with pre-norm RMSNorm. The 256-dim recurrent state is the
cerebellar internal state: it persists across ticks and is what lets
the model predict the consequences of its own actions (forward model)
and choose actions for a desired state (inverse model).

I/O contract (12-DOF biped example; recalculate if DOF changes):
  Input 89 = proprioception 36 (q, qdot, tau x12) + vestibular/body 12
           + foot contact 8 + main-brain target 6 + efference copy 27.
  Inverse output 27 = synergy activations 8 (0-1), stiffness 8 (0.5-2.0),
           damping 8 (0.5-2.0), CPG phase increment 1 (-0.05..0.05),
           foot-placement correction 2 (-0.1..0.1 m).
  Forward output 39 = predicted q (12) + qdot (12) + rpy (3) +
           angular velocity (3) + linear velocity (3) + foot Fz (2) +
           foot CoP (4) at the next tick. The forward head is
           conditioned on the 27-dim action ACTUALLY ISSUED this tick
           (post alpha-blend / spinal veto), approved 2026-12-13:
           without it, external-behaviour training, veto/blending and
           what-if candidate comparison all break
           (data/mujoco_babbling_v2_forward_baseline.md).
  Observation semantics (body-frame package, approved 2026-12-13):
  lin_vel and accel are BODY-frame, ang_vel is body-frame (already
  was; do not rotate), foot CoP is foot-frame, and yaw in rpy is
  zeroed for heading invariance (roll/pitch remain).
  All values are normalised (z-scored) on input and de-normalised by
  the caller; the heads themselves output normalised values, and the
  inverse head's raw outputs are passed through the bounding transforms
  in `bound_inverse_action` before they reach the spinal layer.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Layout of the 89-dim input and 39-dim forward target (documented, not magic)
# ---------------------------------------------------------------------------
INPUT_SLICES = {
    "q": (0, 12),            # joint angles, rad
    "qdot": (12, 24),        # joint velocities, rad/s
    "tau": (24, 36),         # joint torques, Nm
    "rpy": (36, 39),         # base roll/pitch, yaw zeroed (heading-invariant)
    "base_lin_vel": (39, 42),  # BODY frame
    "base_ang_vel": (42, 45),  # BODY frame (native; never rotate)
    "base_accel": (45, 48),  # BODY frame specific force (IMU-style)
    "foot": (48, 56),        # Fz L/R (2), contact L/R (2), foot-frame CoP x/y L/R (4)
    "target": (56, 62),      # vx, vy, yaw rate, height, gait phase sin/cos
    "efference_copy": (62, 89),  # previous inverse action (27)
    # com_v1 (obs_version=2, input_dim=96 only): CoM rel support centre
    # xy, height, CoM vel xy, capture offset xy (sim/com_features.py)
    "com": (89, 96),
    "target_posture": (96, 99),  # desired com xy + support mode
}

FORWARD_SLICES = {
    "q_next": (0, 12),
    "qdot_next": (12, 24),
    "rpy_next": (24, 27),
    "ang_vel_next": (27, 30),
    "lin_vel_next": (30, 33),
    "foot_fz_next": (33, 35),
    "foot_cop_next": (35, 39),
    # com_v1 (forward_dim=44 only): com_rel xy, height, com_vel xy
    "com_next": (39, 44),
}

INVERSE_SLICES = {
    "synergy": (0, 8),       # 0..1
    "stiffness": (8, 16),    # 0.5..2.0
    "damping": (16, 24),     # 0.5..2.0
    "cpg_phase": (24, 25),   # -0.05..0.05 rad/tick
    "foot_place": (25, 27),  # -0.1..0.1 m
}


def bound_inverse_action(raw: torch.Tensor) -> torch.Tensor:
    """Map raw inverse-head outputs (unbounded) to bounded, safe ranges.

    raw: (..., 27). Returns (..., 27) with the ranges in INVERSE_SLICES.
    This is the first safety layer; the spinal layer still clips / vetoes.
    """
    out = torch.empty_like(raw)
    out[..., 0:8] = torch.sigmoid(raw[..., 0:8])                       # synergy 0..1
    out[..., 8:16] = 0.5 + 1.5 * torch.sigmoid(raw[..., 8:16])        # stiffness 0.5..2.0
    out[..., 16:24] = 0.5 + 1.5 * torch.sigmoid(raw[..., 16:24])      # damping 0.5..2.0
    out[..., 24:25] = 0.05 * torch.tanh(raw[..., 24:25])              # CPG phase
    out[..., 25:27] = 0.10 * torch.tanh(raw[..., 25:27])              # foot placement
    return out


def scale_action_for_forward(action: torch.Tensor) -> torch.Tensor:
    """Bounded physical action (..., 27) -> roughly [-1, 1] per dim,
    the forward head's action-conditioning input. Deterministic, no
    fitted statistics, so training and run time always agree."""
    out = torch.empty_like(action)
    out[..., 0:8] = (action[..., 0:8] - 0.5) * 2.0          # synergy 0..1
    out[..., 8:24] = (action[..., 8:24] - 1.25) / 0.75      # stiff/damp 0.5..2
    out[..., 24:25] = action[..., 24:25] / 0.05             # CPG phase
    out[..., 25:27] = action[..., 25:27] / 0.10             # foot placement
    return out


class TrunkBlock(nn.Module):
    """One recurrent block: GRU + residual SiLU MLP, pre-norm RMSNorm."""

    def __init__(self, d_model: int, mlp_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
        )

    def forward(self, x: torch.Tensor, hidden=None):
        # x: (B, T, d_model); hidden: (1, B, d_model) or None
        residual = x
        h = self.norm1(x)
        h, h_n = self.gru(h, hidden)
        x = residual + h
        x = x + self.mlp(self.norm2(x))
        return x, h_n


class CerebellarControlModel(nn.Module):
    """Shared-trunk, dual-head cerebellar control model."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.d_model = int(m["d_model"])
        self.num_layers = int(m["num_layers"])
        self.state_dim = int(m["state_dim"])
        self.input_dim = int(m["input_dim"])
        self.forward_dim = int(m["forward_dim"])
        self.inverse_dim = int(m["inverse_dim"])
        self.num_joints = int(m["num_joints"])
        self.num_synergies = int(m["num_synergies"])

        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.blocks = nn.ModuleList(
            TrunkBlock(self.d_model, int(m["mlp_hidden"]), float(m.get("dropout", 0.0)))
            for _ in range(self.num_layers)
        )
        self.state_proj = nn.Linear(self.d_model, self.state_dim)
        self.state_gru = nn.GRU(self.state_dim, self.state_dim, batch_first=True)
        self.head_norm = nn.RMSNorm(self.state_dim)
        # Forward head: small MLP over (state, issued action). The
        # action input is the bounded physical action scaled by
        # scale_action_for_forward() to roughly [-1, 1].
        self.forward_head = nn.Sequential(
            nn.Linear(self.state_dim + self.inverse_dim, self.state_dim),
            nn.SiLU(),
            nn.Linear(self.state_dim, self.forward_dim),
        )
        self.inverse_head = nn.Linear(self.state_dim, self.inverse_dim)
        # No learned synergy_map: action mapping option (a) puts a
        # fixed full-rank anatomical matrix in the spinal layer
        # (sim/spinal_mapping.py), keeping the spinal baseline
        # independent of learned weights.

    def trunk_state(self, x: torch.Tensor, hidden=None):
        """x: (B, T, 89) -> (state (B,T,state_dim), new_hidden)."""
        h = self.input_proj(x)
        block_hidden = (hidden or {}).get("blocks") if hidden else None
        new_block_hidden = []
        for i, block in enumerate(self.blocks):
            bh = block_hidden[i] if block_hidden is not None else None
            h, h_n = block(h, bh)
            new_block_hidden.append(h_n)
        state_in = self.state_proj(h)
        state_hidden = (hidden or {}).get("state") if hidden else None
        state, state_n = self.state_gru(state_in, state_hidden)
        state = self.head_norm(state)
        return state, {"blocks": new_block_hidden, "state": state_n}

    def predict_forward(self, state: torch.Tensor, issued_action: torch.Tensor):
        """state (B,T,state_dim), issued_action (B,T,27) bounded physical
        (post alpha-blend / veto) -> (B,T,39) normalised next-state."""
        a = scale_action_for_forward(issued_action)
        return self.forward_head(torch.cat([state, a], dim=-1))

    def forward(self, x: torch.Tensor, hidden=None, issued_action=None):
        """x: (B, T, 89). hidden: dict {'blocks': [...], 'state': tensor} or None.
        issued_action: (B, T, 27) bounded physical action actually issued
        (recorded action in training; post-blend/veto action at run time).
        If None, the model's own bounded inverse action is used -- only
        correct when nothing downstream modifies the action.

        Returns (forward_pred, inverse_raw, new_hidden).
        forward_pred: (B, T, 39) normalised predicted next-tick state.
        inverse_raw:  (B, T, 27) UNBOUNDED — call bound_inverse_action first.
        """
        state, new_hidden = self.trunk_state(x, hidden)
        inverse_raw = self.inverse_head(state)
        if issued_action is None:
            issued_action = bound_inverse_action(inverse_raw)
        forward_pred = self.predict_forward(state, issued_action)
        return forward_pred, inverse_raw, new_hidden

    def synergy_to_joints(self, synergy: torch.Tensor) -> torch.Tensor:
        """Map synergy activations (..., 8) in 0..1 to joint deltas (..., 12)
        through the FIXED spinal matrix (sim/spinal_mapping.py)."""
        from sim.spinal_mapping import SYNERGY_MATRIX
        m = torch.as_tensor(SYNERGY_MATRIX, dtype=synergy.dtype,
                            device=synergy.device)
        return (synergy - 0.5) @ m.T  # centred: 0.5 = no correction


def count_params(model: nn.Module) -> dict:
    """Return total / trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def build_model(cfg: dict, device: str = "cpu") -> CerebellarControlModel:
    model = CerebellarControlModel(cfg)
    return model.to(device)
