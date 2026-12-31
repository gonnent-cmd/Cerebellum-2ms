"""Dataset format, normalisation, and mock data generation.

Real data format (one trajectory file, .npz):
  obs        (N, 89) float32 — input ticks, layout in model.INPUT_SLICES
  action     (N, 27) float32 — BOUNDED inverse actions actually executed
  next_state (N, 39) float32 — observed next-tick state, layout in
               model.FORWARD_SLICES (this is what the forward head learns
               to predict; it is NOT the same as obs[t+1] sliced blindly,
               because obs also contains target + efference copy)
  All values are in physical units; the Normalizer converts obs and
  next_state to z-scores using statistics from the training split.
  Action targets are NOT z-scored: the inverse head outputs bounded
  physical values, so its loss divides the physical error by the
  per-dim action std instead (see train.py, audit 2026-12-12).

Mock data (no simulator / robot needed): `generate_mock_sequences`
produces plausible, correlated trajectories from a simple CPG-driven
bipedal dynamics sketch — sinusoidal joint motion, a target velocity
that changes slowly, foot contact alternating with gait phase, and a
teacher action that is a smooth function of state + target. It is
deliberately NOT a physics simulation: it exists so the training,
evaluation and inference code paths can be exercised end to end.
Swap it for sim/ or real logs by writing the same .npz layout.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

INPUT_DIM = 89
FORWARD_DIM = 39
# com_v1 contract (2026-12-29): CoM features appended, old indices kept.
INPUT_DIM_COM = 99
FORWARD_DIM_COM = 44
CONTRACTS = {(INPUT_DIM, FORWARD_DIM), (INPUT_DIM_COM, FORWARD_DIM_COM)}
INVERSE_DIM = 27


class Normalizer:
    """Per-dimension z-score normaliser, fitted on training data.

    `std_floor` (scalar or per-dim array, physical units) is a lower
    bound on the std used for z-scoring. It matters for dimensions that
    are constant in the training data but vary at run time: the
    main-brain target in babbling data is fixed (vx 0.5, vy 0, yaw rate
    0, height 0.75), so its fitted std is 0 and a 1e-6 floor would turn
    a routine target change (vx 0.5 -> 0.6) into a normalised input of
    +100000. Callers fitting an obs normaliser must pass physical
    floors for the target slice (see train.py; audit 2026-12-13).
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray,
                 std_floor: float | np.ndarray = 1e-6):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32),
                              np.asarray(std_floor, dtype=np.float32))

    @classmethod
    def fit(cls, arr: np.ndarray,
            std_floor: float | np.ndarray = 1e-6) -> "Normalizer":
        return cls(arr.mean(axis=0), arr.std(axis=0), std_floor=std_floor)

    def __call__(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.mean) / self.std

    def inverse(self, arr: np.ndarray) -> np.ndarray:
        return arr * self.std + self.mean


class ControlDataset(Dataset):
    """Sliding windows over trajectories.

    Each item: obs (T, 89), action (T, 27), next_state (T, 39).
    The model is trained to predict next_state[t] and action[t] from
    obs[0..t] (causal, via the recurrent trunk); the loss is computed
    over all t in the window.
    """

    def __init__(self, obs: np.ndarray, action: np.ndarray, next_state: np.ndarray,
                 seq_len: int = 64, episode_lengths: np.ndarray | None = None,
                 stride: int | None = None, starts: list | None = None,
                 obs_normalizer: Normalizer | None = None,
                 next_normalizer: Normalizer | None = None):
        # stride: ticks between window starts. Default (None) keeps the
        # original non-overlapping windows (stride = seq_len). Smaller
        # strides reuse ticks across windows: on v2 (seq_len 64) that is
        # 492 windows non-overlapping vs ~30k at stride 1, so the choice
        # changes steps/epoch by orders of magnitude (audit 2026-12-13).
        # It does NOT fix the zero-hidden-state start of each window;
        # that needs burn-in masking or stateful loading, not yet done.
        assert obs.shape[0] == action.shape[0] == next_state.shape[0]
        assert (obs.shape[1], next_state.shape[1]) in CONTRACTS, \
            (obs.shape, next_state.shape)
        assert action.shape[1] == INVERSE_DIM
        # Keep the backing arrays as NumPy (possibly memmaps directly
        # into the uncompressed .npz, see train.load_memmap_episodes)
        # instead of copying ~800 MB into tensors on every resume:
        # with VM restarts every ~10 min, that copy plus the .npz
        # reload was eating most of the restart window before a
        # single step trained (2026-12-15: ~5 steps in 1.5 h). Only
        # the small window slice is converted (and, when normalisers
        # are passed, z-scored) per item in __getitem__; action stays
        # physical either way.
        self.obs = obs if obs.dtype == np.float32 else obs.astype(np.float32)
        self.action = action if action.dtype == np.float32 else action.astype(np.float32)
        self.next_state = (next_state if next_state.dtype == np.float32
                           else next_state.astype(np.float32))
        self.obs_normalizer = obs_normalizer
        self.next_normalizer = next_normalizer
        self.seq_len = seq_len
        self.stride = int(stride) if stride else seq_len
        assert self.stride >= 1
        if starts is not None:
            # Explicit window starts into arrays kept in original
            # (unsplit) order: train/val episodes interleave in the
            # .npz, so the split is expressed by which episodes'
            # starts each dataset gets, with no gather/copy.
            self.starts = list(starts)
        elif episode_lengths is None:
            # Legacy behaviour for mock data (one long sequence). Real
            # collections must pass episode_lengths: without it, windows
            # straddle resets and teach teleporting as physics (audit
            # 2026-12-11, finding 4: 39/255 windows crossed a reset).
            self.starts = list(range(0, len(obs) - seq_len + 1, self.stride))
        else:
            episode_lengths = np.asarray(episode_lengths, dtype=np.int64)
            assert int(episode_lengths.sum()) == len(obs), (
                episode_lengths.sum(), len(obs))
            self.starts = []
            offset = 0
            for length in episode_lengths:
                # Windows fully inside this episode, `stride` apart.
                self.starts.extend(
                    range(offset, offset + int(length) - seq_len + 1, self.stride))
                offset += int(length)

    def __len__(self):
        return max(1, len(self.starts))

    def __getitem__(self, idx):
        s = self.starts[idx % len(self.starts)]
        sl = slice(s, s + self.seq_len)
        # Copy the (small) window, which also handles read-only
        # memmap slices, z-scoring obs/next_state here when
        # normalisers were passed (identical arithmetic to applying
        # them to the whole array up front).
        obs = np.array(self.obs[sl], dtype=np.float32)
        if self.obs_normalizer is not None:
            obs = self.obs_normalizer(obs)
        next_state = np.array(self.next_state[sl], dtype=np.float32)
        if self.next_normalizer is not None:
            next_state = self.next_normalizer(next_state)
        return (torch.from_numpy(obs),
                torch.from_numpy(np.array(self.action[sl], dtype=np.float32)),
                torch.from_numpy(next_state))


def generate_mock_sequences(num_sequences: int, seq_len: int, seed: int = 0):
    """Generate mock trajectories with plausible structure (see module docstring).

    Returns obs (N, 89), action (N, 27), next_state (N, 39) in physical
    units (before normalisation). A fixed seed makes smoke tests repeatable.
    """
    rng = np.random.default_rng(seed)
    total = num_sequences * seq_len
    t = np.arange(total, dtype=np.float32) * 0.002  # 2ms ticks
    phase = 2.0 * np.pi * 1.2 * t  # ~1.2 Hz gait

    # Slowly varying target from the (mock) main brain.
    vx = 0.5 + 0.3 * np.sin(2 * np.pi * 0.05 * t)
    vy = 0.1 * np.sin(2 * np.pi * 0.03 * t + 1.0)
    yaw = 0.05 * np.sin(2 * np.pi * 0.02 * t)
    height = 0.75 + 0.02 * np.sin(2 * np.pi * 0.07 * t)

    # Joint angles: CPG sinusoids + noise; velocities/torques derived.
    q = np.zeros((total, 12), dtype=np.float32)
    for j in range(12):
        q[:, j] = 0.35 * np.sin(phase + j * 0.5) + 0.05 * rng.standard_normal(total)
    qdot = np.gradient(q, 0.002, axis=0).astype(np.float32)
    qdot = np.clip(qdot, -6, 6)
    tau = (8.0 * q + 0.8 * qdot + 0.5 * rng.standard_normal((total, 12))).astype(np.float32)

    # Base state: small roll/pitch oscillation, forward motion.
    # Yaw zeroed (heading-invariant obs, 2026-12-13); lin_vel/accel body-frame.
    rpy = np.stack([0.03 * np.sin(phase), 0.04 * np.sin(phase + 0.7),
                    np.zeros_like(phase)], axis=1).astype(np.float32)
    lin_vel = np.stack([vx, vy, 0.02 * np.sin(phase)], axis=1).astype(np.float32)
    ang_vel = np.stack([0.05 * np.sin(phase), 0.05 * np.cos(phase),
                        yaw], axis=1).astype(np.float32)
    accel = np.stack([0.2 * np.sin(phase), 0.2 * np.cos(phase),
                      9.81 + 0.3 * np.sin(phase)], axis=1).astype(np.float32)

    # Foot contact: alternating support, CoP moving with phase.
    contact_l = (np.sin(phase) > 0).astype(np.float32)
    contact_r = 1.0 - contact_l
    fz = np.stack([400.0 * contact_l + 20 * rng.standard_normal(total),
                   400.0 * contact_r + 20 * rng.standard_normal(total)], axis=1)
    cop = np.stack([0.05 * np.sin(phase), 0.02 * np.cos(phase),
                    0.05 * np.sin(phase + np.pi), 0.02 * np.cos(phase + np.pi)],
                   axis=1).astype(np.float32)
    foot = np.concatenate([fz, contact_l[:, None], contact_r[:, None], cop], axis=1).astype(np.float32)

    target = np.stack([vx, vy, yaw, height, np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)

    # Teacher action: smooth function of state + target (what behaviour
    # cloning / DAgger would imitate before RL refines it).
    synergy = 0.5 + 0.3 * np.sin(phase[:, None] + np.arange(8)[None, :] * 0.8)
    synergy = np.clip(synergy + 0.02 * rng.standard_normal((total, 8)), 0, 1).astype(np.float32)
    stiffness = np.full((total, 8), 1.2, dtype=np.float32) + 0.1 * rng.standard_normal((total, 8))
    damping = np.full((total, 8), 1.0, dtype=np.float32) + 0.1 * rng.standard_normal((total, 8))
    cpg_phase = (0.01 * np.sin(phase)).astype(np.float32)[:, None]
    foot_place = (0.02 * rng.standard_normal((total, 2))).astype(np.float32)
    action = np.concatenate([synergy, stiffness, damping, cpg_phase, foot_place], axis=1).astype(np.float32)

    # Efference copy: previous tick's action (zeros on tick 0).
    eff = np.zeros_like(action)
    eff[1:] = action[:-1]

    obs = np.concatenate([q, qdot, tau, rpy, lin_vel, ang_vel, accel, foot, target, eff], axis=1)
    assert obs.shape[1] == INPUT_DIM, obs.shape

    # Next-tick state: one tick ahead of the corresponding state fields.
    next_state = np.zeros((total, FORWARD_DIM), dtype=np.float32)
    q_next = np.roll(q, -1, axis=0); q_next[-1] = q[-1]
    qdot_next = np.roll(qdot, -1, axis=0); qdot_next[-1] = qdot[-1]
    rpy_next = np.roll(rpy, -1, axis=0); rpy_next[-1] = rpy[-1]
    ang_next = np.roll(ang_vel, -1, axis=0); ang_next[-1] = ang_vel[-1]
    lin_next = np.roll(lin_vel, -1, axis=0); lin_next[-1] = lin_vel[-1]
    fz_next = np.roll(fz, -1, axis=0); fz_next[-1] = fz[-1]
    cop_next = np.roll(cop, -1, axis=0); cop_next[-1] = cop[-1]
    next_state = np.concatenate([q_next, qdot_next, rpy_next, ang_next, lin_next, fz_next, cop_next], axis=1)
    assert next_state.shape[1] == FORWARD_DIM, next_state.shape
    return obs, action, next_state
