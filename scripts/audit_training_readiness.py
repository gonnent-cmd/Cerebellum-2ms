"""Training-readiness audit (NumPy only; no torch needed).

Quantifies three branch-independent issues found 2026-12-13, before any
Stage-1 training run and regardless of the pending decisions (action
mapping, forward-head conditioning, body-frame package, example biped
vs G1):

1. Constant main-brain target dims + normaliser std floor: babbling
   data holds target vx/vy/yaw-rate/height constant, so fitted std is
   0; with the old 1e-6 floor a routine target change normalises to
   ~1e5. Fixed by physical std floors in train.py / data.Normalizer.
2. Window count and steps/epoch: non-overlapping windows (stride =
   seq_len) give few hundred windows on v2, so full-config training is
   ~7 optimiser steps/epoch; most windows also start mid-episode with
   zero recurrent hidden state while the loss covers every tick.
3. Dataset scale: v2 is 65.7 s of ticks total. Collection is cheap in
   MuJoCo (measured 2 episodes in ~0.95 s incl. startup, 2026-12-13),
   so re-collection after the pending decisions should scale episodes
   and vary conditions, not repeat 40 same-target episodes.

Run: python3 scripts/audit_training_readiness.py [data/mujoco_babbling_v2.npz]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

TARGET_DIMS = {56: ("target vx", 0.6), 57: ("target vy", 0.1),
               58: ("target yaw rate", 0.1), 59: ("target height", 0.80)}
TARGET_FLOORS = {56: 0.25, 57: 0.15, 58: 0.20, 59: 0.05}


def windows(lens, seq_len, stride):
    return sum(max(0, (int(l) - seq_len) // stride + 1) if l >= seq_len else 0
               for l in lens)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/mujoco_babbling_v2.npz")
    d = np.load(path)
    obs, lens = d["obs"], np.asarray(d["episode_lengths"])
    train_lens = [int(l) for i, l in enumerate(lens) if (i + 1) % 5 != 0]
    print(f"{path}: obs {obs.shape}, {len(lens)} episodes, "
          f"{len(obs) * 0.002:.1f} s of ticks; train split "
          f"{sum(train_lens)} ticks / {len(train_lens)} episodes")

    print("\n[1] constant target dims and normaliser explosion")
    for dim, (name, new_val) in TARGET_DIMS.items():
        mean, std = float(obs[:, dim].mean()), float(obs[:, dim].std())
        old = (new_val - mean) / max(std, 1e-6)
        new = (new_val - mean) / max(std, TARGET_FLOORS[dim])
        print(f"  {name}: train mean {mean:.3f} std {std:.2g}; "
              f"value {new_val} -> z {old:.0f} (old 1e-6 floor), "
              f"z {new:.2f} (physical floor {TARGET_FLOORS[dim]})")

    print("\n[2] windows and optimiser steps (train split)")
    for seq_len, batch, epochs, label in [(64, 64, 10, "full"), (16, 8, 1, "tiny")]:
        for stride in [seq_len, 8, 1]:
            w = windows(train_lens, seq_len, stride)
            steps = math.ceil(w / batch)
            print(f"  {label} seq_len {seq_len} stride {stride}: {w} windows, "
                  f"{steps} steps/epoch, {steps * epochs} total")
        w = windows(train_lens, seq_len, seq_len)
        print(f"  {label}: only {len(train_lens)}/{w} non-overlapping windows "
              f"start at an episode's first tick; the rest start mid-episode "
              f"with zero hidden state, loss over all {seq_len} ticks")

    print("\n[3] scale")
    print(f"  total ticks {len(obs)} = {len(obs) * 0.002:.1f} s; "
          f"mean episode {lens.mean():.0f} ticks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
