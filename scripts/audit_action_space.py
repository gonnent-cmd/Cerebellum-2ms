"""NumPy-only audit of the 27-dim action space as wired in the sim/training.

Findings checked (2026-12-12, see data/action_space_audit.md):
1. The fixed synergy mixing matrix sin(i*0.8 + j*0.5) has rank 2, so the
   8 synergy activations reach the joints through only 2 directions.
2. MuJoCo PD gains use only the MEAN of the 8 stiffness and 8 damping
   dims, so 14 of those 16 dims have no effect on dynamics.
   Effective action channels in sim: 2 + 1 + 1 + 1 (CPG) + 2 (foot) = 7/27.
3. The inverse loss compared bounded physical actions against z-scored
   targets: even a perfect action scored RMSE ~1.28 on v2 statistics.

Run: .venv-mujoco/bin/python scripts/audit_action_space.py
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "mujoco_babbling_v2.npz"


def main() -> int:
    d = np.load(DATA)
    a = d["action"].astype(float)
    obs = d["obs"].astype(float)
    lens = d["episode_lengths"]
    print(f"{DATA.name}: action={a.shape} episodes={len(lens)}")

    mixing = np.sin(np.arange(12)[:, None] * 0.8 + np.arange(8)[None, :] * 0.5)
    sv = np.linalg.svd(mixing, compute_uv=False)
    print(f"\nsynergy mixing 12x8 rank={np.linalg.matrix_rank(mixing)} "
          f"singular values={np.round(sv, 6)}")
    # sin(i*0.8+j*0.5) = sin(0.8i)cos(0.5j) + cos(0.8i)sin(0.5j): rank <= 2.

    for name, x in [("stiffness", a[:, 8:16]), ("damping", a[:, 16:24])]:
        mean_ch = x.mean(1, keepdims=True)
        print(f"{name}: total var={x.var():.5f} mean-channel var={mean_ch.var():.5f} "
              f"invisible deviation var={(x - mean_ch).var():.5f} "
              f"({100 * (x - mean_ch).var() / x.var():.0f}% invisible to sim)")
    print("effective channels in MuJoCo sim: synergy 2 + stiffness-mean 1 + "
          "damping-mean 1 + CPG 1 + foot-placement 2 = 7 of 27")

    mu, sd = a.mean(0), a.std(0)
    z = (a - mu) / sd
    for name, pred in [("perfect action", a),
                       ("dataset mean", np.broadcast_to(mu, a.shape))]:
        print(f"\n{name}: RMSE vs z-scored target (old inverse loss) "
              f"{np.sqrt(np.mean((pred - z) ** 2)):.4f}; "
              f"vs physical target {np.sqrt(np.mean((pred - a) ** 2)):.4f}; "
              f"std-normalised {np.sqrt(np.mean(((pred - a) / sd) ** 2)):.4f}")

    mask = np.ones(len(a), bool)
    mask[np.cumsum(np.r_[0, lens[:-1]])] = False  # drop episode starts
    prev, cur = obs[mask, 62:89], a[mask]
    print(f"\ncopying previous action (efference copy) predicts current "
          f"babbling action with physical RMSE "
          f"{np.sqrt(np.mean((prev - cur) ** 2)):.4f} vs predicting the mean "
          f"{np.sqrt(np.mean((cur - mu) ** 2)):.4f} "
          f"(mean per-dim corr {np.mean([np.corrcoef(prev[:, i], cur[:, i])[0, 1] for i in range(27)]):.3f})")
    print("=> inverse loss on babbling data mostly rewards copying the "
          "efference copy, not desired-state control (Stage 1 is "
          "forward-only in TRAINING_PLAN.md for this reason).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
