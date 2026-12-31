"""NumPy-only checks on mujoco_babbling_v2.npz (no torch needed).

Two questions that apply whichever branch is chosen next (train a small
config on the example biped, or define a Unitree G1 config and re-collect):

1. Can the world-frame linear velocity in obs / next_state be converted
   to body frame offline, without re-collecting?  (obs carries rpy at
   36:39 and lin_vel at 39:42; next_state carries rpy_next at 24:27 and
   lin_vel_next at 30:33, so yes -- this script quantifies how much the
   conversion changes vx, overall and late in episodes where yaw drifted.)

2. How much does the forward model lose by not seeing the action that is
   about to be issued?  The scaffold's forward head reads only the shared
   trunk state from obs (which contains the *previous* action as efference
   copy, obs 62:89), never the current action.  A ridge-regression forward
   model is trained here on 32 episodes and tested on the other 8
   (every 5th episode), with obs only vs obs + current action, against a
   persistence baseline (next state = current state).

Run:  python3 scripts/analyze_v2_forward_baseline.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "mujoco_babbling_v2.npz"
GROUPS = {"q": (0, 12), "qdot": (12, 24), "rpy": (24, 27), "ang_vel": (27, 30),
          "lin_vel": (30, 33), "Fz": (33, 35), "CoP": (35, 39)}


def to_body_frame(rpy: np.ndarray, v_world: np.ndarray) -> np.ndarray:
    """v_body = R^T v_world with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    v = v_world.astype(float)
    a = np.stack([v[:, 0],
                  np.cos(r) * v[:, 1] + np.sin(r) * v[:, 2],
                  -np.sin(r) * v[:, 1] + np.cos(r) * v[:, 2]], axis=1)
    b = np.stack([np.cos(p) * a[:, 0] - np.sin(p) * a[:, 2],
                  a[:, 1],
                  np.sin(p) * a[:, 0] + np.cos(p) * a[:, 2]], axis=1)
    return np.stack([np.cos(y) * b[:, 0] + np.sin(y) * b[:, 1],
                     -np.sin(y) * b[:, 0] + np.cos(y) * b[:, 1],
                     b[:, 2]], axis=1)


def body_frame_report(obs: np.ndarray, lens: np.ndarray) -> None:
    rpy, v = obs[:, 36:39], obs[:, 39:42]
    vb = to_body_frame(rpy, v)
    yaw = rpy[:, 2]
    print("== body-frame conversion (offline, from stored rpy) ==")
    print(f"world vx mean {v[:,0].mean():+.3f}  body vx mean {vb[:,0].mean():+.3f} m/s")
    print(f"|yaw| mean {np.abs(yaw).mean():.3f}  p90 {np.quantile(np.abs(yaw),.9):.3f}  "
          f"max {np.abs(yaw).max():.3f} rad;  |yaw|>0.3 on {100*(np.abs(yaw)>0.3).mean():.1f}% of ticks")
    print(f"per-tick |body vx - world vx|: mean {np.abs(vb[:,0]-v[:,0]).mean():.3f}  "
          f"p90 {np.quantile(np.abs(vb[:,0]-v[:,0]),.9):.3f} m/s")
    pos = np.concatenate([np.arange(l) / l for l in lens])
    for lo, hi in [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]:
        m = (pos >= lo) & (pos < hi)
        print(f"  episode position {lo:.2f}-{hi:.2f}: world vx {v[m,0].mean():+.3f}  "
              f"body vx {vb[m,0].mean():+.3f}  |yaw| {np.abs(yaw[m]).mean():.3f}  "
              f"mean |diff| {np.abs(vb[m,0]-v[m,0]).mean():.3f} m/s")


def forward_baseline(obs, act, nxt, lens) -> None:
    ep = np.repeat(np.arange(len(lens)), lens)
    test = np.isin(ep, np.arange(4, len(lens), 5))  # 8 held-out episodes
    train = ~test
    # Current state in the 39-dim forward layout, from obs slices.
    cur = np.concatenate([obs[:, 0:24], obs[:, 36:39], obs[:, 42:45],
                          obs[:, 39:42], obs[:, 48:50], obs[:, 52:56]], axis=1)
    ym, ys = nxt[train].mean(0), nxt[train].std(0) + 1e-9

    def report(name: str, pred: np.ndarray) -> None:
        err = (pred - nxt[test]) / ys
        per = {k: round(float(np.sqrt((err[:, a:b] ** 2).mean())), 4)
               for k, (a, b) in GROUPS.items()}
        print(f"{name:22s} normalised RMSE {np.sqrt((err**2).mean()):.4f}  {per}")

    def ridge(x: np.ndarray, lam: float = 1.0) -> np.ndarray:
        xm, xs = x[train].mean(0), x[train].std(0) + 1e-9
        xtr = np.c_[np.ones(train.sum()), (x[train] - xm) / xs]
        xte = np.c_[np.ones(test.sum()), (x[test] - xm) / xs]
        w = np.linalg.solve(xtr.T @ xtr + lam * np.eye(xtr.shape[1]),
                            xtr.T @ ((nxt[train] - ym) / ys))
        return xte @ w * ys + ym

    print("\n== one-tick (2 ms) forward model, held-out episodes ==")
    print(f"train {train.sum()} ticks / test {test.sum()} ticks (8 episodes)")
    report("persistence", cur[test])
    report("ridge obs only", ridge(obs))
    report("ridge obs + action", ridge(np.concatenate([obs, act], axis=1)))


def main() -> int:
    d = np.load(DATA)
    obs = d["obs"].astype(float)
    act = d["action"].astype(float)
    nxt = d["next_state"].astype(float)
    lens = d["episode_lengths"]
    print(f"{DATA.name}: obs={obs.shape} action={act.shape} next_state={nxt.shape} "
          f"episodes={len(lens)}")
    body_frame_report(obs, lens)
    forward_baseline(obs, act, nxt, lens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
