"""Real-time inference stub: validation, clipping, alpha decay, spinal veto.

This is the runtime that would sit between the sensors and the spinal
layer. It is deliberately conservative:

  1. Validate every input tick: finite, in range, no NaN/Inf. An invalid
     tick is treated exactly like a timeout (alpha decays, spinal baseline
     is used) — never passed to the model.
  2. Run one model tick (batch 1, seq len 1) with the persistent
     recurrent hidden state carried across ticks.
  3. Bound the inverse action (sigmoid / tanh transforms in the model),
     then let the spinal layer veto / clip it. The spinal veto hook is a
     callable supplied by the caller; the default veto only enforces the
     hard joint/torque limits in `LIMITS`.
  4. Alpha fusion, no hard switchover:
       output = spinal_baseline + alpha * (model_correction)
     alpha starts at 1.0 and decays smoothly (time constant 20-50ms)
     whenever the model times out, the prediction error is large, or the
     output is illegal. It recovers toward 1.0 only after the model has
     produced valid outputs for `recover_ticks` consecutive ticks.
     Prediction error is the *soft* fault signal: every tick, the
     forward head's prediction from the previous tick is compared with
     the state actually observed now; a large error means the model no
     longer understands this body, so alpha decays even though the model
     answered on time. (Timeout is the hard fault; prediction error is
     the soft fault. Both decay alpha; neither switches controllers.)
  5. A timeout is simulated by the caller passing `timed_out=True`
     (e.g. the watchdog fired). In production the watchdog, not the
     model, decides this.

This stub does NOT talk to real hardware. `spinal_baseline_fn` is the
integration point for the real spinal controller (CPG + PD + reflexes).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .model import bound_inverse_action

# Hard limits for the 12-DOF biped example (physical units, before normalisation).
LIMITS = {
    "q": (-2.6, 2.6),        # rad
    "qdot": (-8.0, 8.0),     # rad/s
    "tau": (-120.0, 120.0),  # Nm
}

# Indices of the 39 forward-target fields inside the 89-dim observation.
# Forward layout: q(12) qdot(12) rpy(3) ang_vel(3) lin_vel(3) Fz(2) CoP(4).
# Obs layout:      q(0:12) qdot(12:24) rpy(36:39) ang_vel(42:45) lin_vel(39:42)
#                  Fz(48:50) CoP(52:56).
# NOTE: the forward head is trained to predict next_state normalised by
# the *next_state* normaliser, which has different statistics from the
# obs normaliser — so the comparison below normalises the observed state
# with `normalizer_next`, not `normalizer_obs`.
OBS_TO_FORWARD_IDX = (
    list(range(0, 24)) + [36, 37, 38, 42, 43, 44, 39, 40, 41, 48, 49, 52, 53, 54, 55]
)
# com_v1 (96/44): forward com_next = obs com_rel/height/vel at 89:94.
OBS_TO_FORWARD_IDX_COM = OBS_TO_FORWARD_IDX + [89, 90, 91, 92, 93]

# Bounded-action ranges (model.INVERSE_SLICES), for final clipping of
# the fused action and for sanitising an invalid spinal baseline.
ACTION_LO = np.array([0.0] * 8 + [0.5] * 16 + [-0.05, -0.1, -0.1], dtype=np.float32)
ACTION_HI = np.array([1.0] * 8 + [2.0] * 16 + [0.05, 0.1, 0.1], dtype=np.float32)
NEUTRAL_ACTION = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8 + [0.0, 0.0, 0.0],
                          dtype=np.float32)


def _sanitise_baseline(spinal_baseline: np.ndarray) -> np.ndarray:
    """Return a finite, in-bounds baseline; neutral action if unusable."""
    a = np.asarray(spinal_baseline, dtype=np.float32)
    if a.shape != (27,) or not np.all(np.isfinite(a)):
        return NEUTRAL_ACTION.copy()
    return np.clip(a, ACTION_LO, ACTION_HI)


def _obs_in_range(obs: np.ndarray) -> bool:
    """Hard range check on q / qdot / tau (LIMITS). Finite but wildly
    out-of-range sensor values are an invalid tick, not model input:
    normalised, they would be enormous (audit 2026-12-13)."""
    return bool(
        np.all((obs[0:12] >= LIMITS["q"][0]) & (obs[0:12] <= LIMITS["q"][1]))
        and np.all((obs[12:24] >= LIMITS["qdot"][0]) & (obs[12:24] <= LIMITS["qdot"][1]))
        and np.all((obs[24:36] >= LIMITS["tau"][0]) & (obs[24:36] <= LIMITS["tau"][1]))
    )


def default_spinal_veto(obs_physical: np.ndarray, action_bounded: np.ndarray):
    """Default spinal veto: enforce hard limits, return (action, vetoed).

    The real spinal layer would also run CPG + reflexes here and could
    replace the action entirely. This stub only clips.
    """
    vetoed = False
    a = action_bounded.copy()
    # Synergy / stiffness / damping are already bounded by construction;
    # the veto's job here is to catch NaN and out-of-range values.
    if not np.all(np.isfinite(a)):
        vetoed = True
        # Neutral bounded action (the old nan=0.5 fill put CPG phase and
        # foot placement outside their +-0.05 / +-0.1 ranges).
        a = np.where(np.isfinite(a), a, NEUTRAL_ACTION)
    return np.clip(a, ACTION_LO, ACTION_HI), vetoed


class RealTimeCerebellum:
    """Stateful 2ms-tick controller wrapping the cerebellar model."""

    def __init__(self, model, normalizer_obs=None, normalizer_next=None,
                 alpha_tau_ms: float = 30.0,
                 recover_ticks: int = 25, spinal_veto_fn=None, device: str = "cpu",
                 pred_error_threshold: float = 0.5,
                 initial_alpha: float = 1.0, alpha_cap: float = 1.0):
        """normalizer_next: Normalizer fitted on next_state (39 dims).

        Required for the prediction-error health signal: without it the
        forward head's prediction cannot be compared with the observed
        state (different normalisation statistics), so the error stays
        NaN and only timeout / illegal-output faults decay alpha.
        pred_error_threshold: normalised RMSE above which alpha decays.
        0.5 is 5x the Stage-1 gate (forward RMSE < 0.1) in TRAINING_PLAN.md.
        initial_alpha / alpha_cap: TRAINING_PLAN Stage 5 raises alpha in
        caps (0 -> 0.3 -> 0.6 -> 1.0) and shadow mode is alpha 0; set
        both per session instead of editing code. Defaults preserve the
        original behaviour (start and cap at 1.0).
        """
        self.model = model
        self.model.eval()
        self.device = device
        self.normalizer_obs = normalizer_obs
        self.normalizer_next = normalizer_next
        self.pred_error_threshold = pred_error_threshold
        self.alpha_cap = float(np.clip(alpha_cap, 0.0, 1.0))
        self.alpha = float(np.clip(initial_alpha, 0.0, self.alpha_cap))
        self.alpha_tau_ms = alpha_tau_ms
        self.recover_ticks = recover_ticks
        self._good_ticks = 0
        self.hidden = None
        self.spinal_veto_fn = spinal_veto_fn or default_spinal_veto
        # NaN until two consecutive valid ticks have been seen (the first
        # tick only stores a prediction; there is nothing to compare yet).
        self.last_prediction_error = float("nan")
        self._prev_forward_pred = None  # (39,) normalised, from previous tick

    def _decay_alpha(self, dt_ms: float = 2.0):
        self.alpha *= math.exp(-dt_ms / self.alpha_tau_ms)
        self._good_ticks = 0

    # inference_mode (not no_grad): measured 2026-12-26 batch-1 full
    # tick median 2.35 -> 2.19 ms on the dev VM with bit-identical
    # outputs (scripts/latency_optim_probe.py). Hidden state tensors
    # are created and consumed only inside step(), so inference
    # tensors never escape to callers. Pair with torch threads = 1
    # at the call site: threads = 2 gave a ~30 ms p99 spike every
    # round on the 1.5-core VM (thread-pool synchronisation on tiny
    # batch-1 matrices), threads = 1 removed it (p99 ~3.5 ms).
    @torch.inference_mode()
    def step(self, obs_physical: np.ndarray, spinal_baseline: np.ndarray,
             timed_out: bool = False, dt_ms: float = 2.0):
        """One tick.

        obs_physical: (89,) physical units. spinal_baseline: (27,) the
        spinal layer's action for this tick (same layout as the model action).
        Returns dict with action (27, bounded, alpha-fused), alpha,
        prediction_error (NaN until two consecutive valid ticks have been
        seen), vetoed flag.
        """
        baseline = _sanitise_baseline(spinal_baseline)
        if (timed_out or obs_physical.shape != (self.model.input_dim,)
                or not np.all(np.isfinite(obs_physical))
                or not _obs_in_range(obs_physical)):
            self._decay_alpha(dt_ms)
            # The stored prediction was for the tick after it was made;
            # after a gap it must not be compared with a later state.
            self._prev_forward_pred = None
            return {"action": baseline, "alpha": self.alpha,
                    "prediction_error": float("nan"), "vetoed": True, "timed_out": True}

        x = obs_physical.astype(np.float32)
        if self.normalizer_obs is not None:
            # Clip normalised inputs: a sensor spike or an out-of-training
            # target must not reach the model as a huge z-score.
            x = np.clip(self.normalizer_obs(x), -10.0, 10.0)
        xt = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        state, self.hidden = self.model.trunk_state(xt, self.hidden)
        inv_raw = self.model.inverse_head(state)
        _elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inv = bound_inverse_action(inv_raw).cpu().numpy()[0, 0]

        # --- prediction-error health signal (soft fault) -------------------
        # Compare the previous tick's forward prediction with the state
        # actually observed now. Runs before the finite-output check so a
        # bad prediction is recorded even if this tick's action is unusable.
        if self.normalizer_next is not None and self._prev_forward_pred is not None:
            idx = (OBS_TO_FORWARD_IDX_COM if self.model.forward_dim == 44
                   else OBS_TO_FORWARD_IDX)
            current_state = obs_physical[idx].astype(np.float32)
            current_state_n = self.normalizer_next(current_state)
            err = float(np.sqrt(np.mean((self._prev_forward_pred - current_state_n) ** 2)))
            self.last_prediction_error = err
            if err > self.pred_error_threshold:
                # Soft fault: model answered on time but no longer
                # understands the body — decay alpha like a timeout.
                # The stored prediction was conditioned on the action
                # actually issued last tick (post-blend/veto), so this
                # error measures body misunderstanding, not the veto.
                self._decay_alpha(dt_ms)

        if not np.all(np.isfinite(inv)):
            self._decay_alpha(dt_ms)
            self._prev_forward_pred = None
            return {"action": baseline, "alpha": self.alpha,
                    "prediction_error": float("nan"), "vetoed": True, "timed_out": False}

        action, vetoed = self.spinal_veto_fn(obs_physical, inv)
        if vetoed:
            self._decay_alpha(dt_ms)
        else:
            self._good_ticks += 1
            if self._good_ticks >= self.recover_ticks:
                # Recover smoothly toward the session cap (Stage 5).
                self.alpha = min(self.alpha_cap,
                                 self.alpha + dt_ms / self.alpha_tau_ms)

        fused = baseline + self.alpha * (action - baseline)
        fused = np.clip(fused, ACTION_LO, ACTION_HI).astype(np.float32)
        # Forward prediction conditioned on the ACTUALLY ISSUED fused
        # action; compared against next tick's observed state above.
        if self.normalizer_next is not None:
            issued = torch.from_numpy(fused).unsqueeze(0).unsqueeze(0).to(self.device)
            self._prev_forward_pred = self.model.predict_forward(state, issued).cpu().numpy()[0, 0]
        return {"action": fused, "alpha": self.alpha,
                "prediction_error": self.last_prediction_error,
                "vetoed": vetoed, "timed_out": False,
                "model_step_ms": _elapsed_ms}
