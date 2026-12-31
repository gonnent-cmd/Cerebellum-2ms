"""Collect motor-babbling trajectories from a MuJoCo body (example
biped or Unitree G1, --body g1).

Stage 3 of the ladder in TRAINING_PLAN.md (in-place exploration /
motor babbling): smooth random actions
in the real physics engine, saved in the .npz layout robot_control/
data.py already reads: obs (N, 89), action (N, 27), next_state (N, 39).

Policies:
  babbling (default): synergy does a slow random walk around 0.5,
    stiffness/damping jitter around 1.2/1.0, small CPG phase and foot
    placement noise; actions are low-pass filtered so consecutive ticks
    stay physically plausible.
  teacher: the smooth sinusoidal teacher from data.generate_mock_sequences.

Episodes end on a fall (real physics: the open-loop CPG gait falls
after ~0.3-0.8 s) or max_steps. Falls are data, not errors — the
forward model must learn what leads to them.

Run from the project root with the MuJoCo venv:
  .venv-mujoco/bin/python -m scripts.collect_mujoco_data --episodes 40 --out data/mujoco_babbling.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.g1_sim import load_g1_sim
from sim.mujoco_sim import load_mujoco_sim

# next_state fields (FORWARD_SLICES) taken from the next obs:
# q (0:12), qdot (12:24), rpy (36:39), ang_vel (42:45),
# lin_vel (39:42), foot Fz (48:50), foot CoP (52:56).
NEXT_SLICES = [(0, 12), (12, 24), (36, 39), (42, 45), (39, 42), (48, 50), (52, 56)]


def _next_state_from_obs(obs_next: np.ndarray) -> np.ndarray:
    parts = [obs_next[a:b] for a, b in NEXT_SLICES]
    if len(obs_next) >= 96:  # com_v1: append com_rel_xy, height, com_vel_xy
        parts.append(obs_next[89:94])
    return np.concatenate(parts).astype(np.float32)


def babbling_action(rng: np.random.Generator, prev: np.ndarray, t: int) -> np.ndarray:
    # Widened 2026-12-11 (audit finding 3): the first collection only
    # covered synergy 0.26-0.77, CPG phase +-0.0076, foot placement
    # +-0.023 m, so an inverse model would extrapolate everywhere else.
    target = np.zeros(27, dtype=np.float32)
    target[0:8] = np.clip(0.5 + 0.45 * rng.standard_normal(8), 0.0, 1.0)
    target[8:16] = np.clip(1.2 + 0.45 * rng.standard_normal(8), 0.5, 2.0)
    target[16:24] = np.clip(1.0 + 0.45 * rng.standard_normal(8), 0.5, 2.0)
    target[24] = 0.025 * rng.standard_normal()
    target[25:27] = 0.06 * rng.standard_normal(2)
    # Low-pass: babbling moves slowly, one tick at a time.
    return (0.85 * prev + 0.15 * target).astype(np.float32)


def teacher_action(t: int) -> np.ndarray:
    a = np.zeros(27, dtype=np.float32)
    ph = 2 * np.pi * 1.2 * t * 0.002
    a[0:8] = np.clip(0.5 + 0.3 * np.sin(ph + np.arange(8) * 0.8), 0, 1)
    a[8:16] = 1.2
    a[16:24] = 1.0
    a[24] = 0.01 * np.sin(ph)
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", choices=["babbling", "teacher"], default="babbling")
    ap.add_argument("--out", default="data/mujoco_babbling.npz")
    ap.add_argument("--body", choices=["biped", "g1"], default="biped")
    ap.add_argument("--com-v1", action="store_true",
                    help="obs_version=2: append 7 CoM dims (96/44 contract)")
    ap.add_argument("--target-vx-min", type=float, default=None,
                    help="sample per-episode target vx uniformly in "
                         "[min, max]; default keeps the sim target fixed")
    args = ap.parse_args()

    loader = load_g1_sim if args.body == "g1" else load_mujoco_sim
    sim = loader(seed=args.seed, max_steps=args.max_steps,
                 obs_version=2 if args.com_v1 else 1)
    rng = np.random.default_rng(args.seed + 1)
    all_obs, all_act, all_next = [], [], []
    ep_lens, falls = [], 0
    for ep in range(args.episodes):
        if args.target_vx_min is not None and args.body == "g1":
            sim.target_vx = float(rng.uniform(args.target_vx_min, 0.8))
        obs = sim.reset()
        prev = np.zeros(27, dtype=np.float32)
        prev[0:8] = 0.5
        prev[8:16] = 1.2
        prev[16:24] = 1.0
        ep_obs, ep_act = [obs], []
        done, n = False, 0
        while not done:
            act = (babbling_action(rng, prev, n) if args.policy == "babbling"
                   else teacher_action(n))
            prev = act
            obs_next, _r, done, info = sim.step(act)
            ep_obs.append(obs_next)
            ep_act.append(act)
            n += 1
        if info["fallen"]:
            falls += 1
        ep_lens.append(n)
        ep_obs = np.stack(ep_obs)          # (n+1, 89)
        ep_act = np.stack(ep_act)          # (n, 27)
        ep_next = np.stack([_next_state_from_obs(o) for o in ep_obs[1:]])
        all_obs.append(ep_obs[:-1])
        all_act.append(ep_act)
        all_next.append(ep_next)

    obs = np.concatenate(all_obs).astype(np.float32)
    act = np.concatenate(all_act).astype(np.float32)
    nxt = np.concatenate(all_next).astype(np.float32)
    assert obs.shape[1] in (89, 99) and act.shape[1] == 27 and nxt.shape[1] in (39, 44)
    assert np.isfinite(obs).all() and np.isfinite(act).all() and np.isfinite(nxt).all()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # episode_lengths: added 2026-12-11 (audit finding 4) so training
    # windows never straddle a reset; ControlDataset consumes it.
    np.savez_compressed(out, obs=obs, action=act, next_state=nxt,
                        episode_lengths=np.asarray(ep_lens, dtype=np.int64))
    print(f"saved {out}: obs={obs.shape} action={act.shape} next_state={nxt.shape}")
    print(f"episodes={args.episodes} falls={falls} "
          f"ep_len mean={np.mean(ep_lens):.0f} min={min(ep_lens)} max={max(ep_lens)}")
    print(f"obs |q| max={np.abs(obs[:, 0:12]).max():.2f} |qdot| max={np.abs(obs[:, 12:24]).max():.2f} "
          f"|tau| max={np.abs(obs[:, 24:36]).max():.1f} Fz max={obs[:, 48:50].max():.1f} "
          f"accel z mean={obs[:, 47].mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
