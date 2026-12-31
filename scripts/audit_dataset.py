"""Audit a collected babbling dataset before any training on it.

Checks (audit_simulation_training_data skill): shapes/NaN, episode
structure, achieved vs commanded velocity (sign!), first-tick sign,
action coverage per dim vs bounds, target variation, fall modes,
force tails, yaw-zero / CoP-range semantics, next_state consistency.

Usage: .venv-mujoco/bin/python scripts/audit_dataset.py data/<file>.npz
Writes data/<file>_audit.md beside the dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NEXT_SLICES = [(0, 12), (12, 24), (36, 39), (42, 45), (39, 42), (48, 50), (52, 56)]
ACTION_LO = np.array([0.0] * 8 + [0.5] * 16 + [-0.05, -0.1, -0.1])
ACTION_HI = np.array([1.0] * 8 + [2.0] * 16 + [0.05, 0.1, 0.1])


def main():
    path = Path(sys.argv[1])
    d = np.load(path)
    obs, act, nxt = d["obs"], d["action"], d["next_state"]
    lens = np.asarray(d["episode_lengths"], dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(lens)])
    lines = [f"# Dataset audit — {path.name}", ""]
    lines.append(f"obs {obs.shape}, action {act.shape}, next_state {nxt.shape}, "
                 f"{len(lens)} episodes, ep_len mean {lens.mean():.0f} "
                 f"min {lens.min()} max {lens.max()}, total {lens.sum()} ticks "
                 f"({lens.sum() * 0.002:.1f} s).")
    lines.append(f"NaN/inf: obs {not np.isfinite(obs).all()}, "
                 f"action {not np.isfinite(act).all()}, next {not np.isfinite(nxt).all()}.")
    assert int(lens.sum()) == len(obs)

    vx, target_vx = obs[:, 39], obs[:, 56]
    lines.append(f"Body-frame vx mean {vx.mean():+.3f} m/s vs target mean "
                 f"{target_vx.mean():+.3f} (target range {target_vx.min():+.2f}.."
                 f"{target_vx.max():+.2f}); {100 * np.mean(vx > 0):.1f}% of ticks vx>0.")
    first_vx = np.mean([vx[bounds[i]:bounds[i] + 10].mean() for i in range(len(lens))])
    lines.append(f"First-10-ticks vx mean {first_vx:+.3f} m/s (sign check).")
    lines.append(f"Yaw obs max |.| {np.abs(obs[:, 38]).max():.2e} (must be 0), "
                 f"next yaw max {np.abs(nxt[:, 26]).max():.2e}.")
    lines.append(f"CoP x range {obs[:, [52, 54]].min():+.3f}..{obs[:, [52, 54]].max():+.3f} m, "
                 f"y range {obs[:, [53, 55]].min():+.3f}..{obs[:, [53, 55]].max():+.3f} m (foot-frame).")
    fz = obs[:, 48:50]
    lines.append(f"Foot Fz mean total {fz.sum(axis=1).mean():.0f} N, per-foot max "
                 f"{fz.max():.0f} N, p99 {np.percentile(fz, 99):.0f} N (heavy tail: "
                 f"report forward RMSE excluding top-1% |Fz| ticks).")
    lines.append(f"|q| max {np.abs(obs[:, 0:12]).max():.2f} rad, |qdot| max "
                 f"{np.abs(obs[:, 12:24]).max():.2f} rad/s, |tau| max "
                 f"{np.abs(obs[:, 24:36]).max():.0f} N·m, accel z mean {obs[:, 47].mean():.2f}.")

    # fall modes: pitch/roll sign at episode end
    ends = [obs[bounds[i + 1] - 1] for i in range(len(lens))]
    pitch_end = np.array([e[37] for e in ends])
    roll_end = np.array([e[36] for e in ends])
    capped = int(np.sum(lens >= lens.max())) if lens.max() >= 1000 else 0
    lines.append(f"Episode ends: pitch>0.3 {int(np.sum(pitch_end > 0.3))}, "
                 f"pitch<-0.3 {int(np.sum(pitch_end < -0.3))}, "
                 f"|roll|>0.3 {int(np.sum(np.abs(roll_end) > 0.3))}, "
                 f"other/capped {len(lens) - int(np.sum(np.abs(pitch_end) > 0.3))}.")

    # action coverage
    cov = []
    for j in range(27):
        lo, hi = act[:, j].min(), act[:, j].max()
        span = (hi - lo) / (ACTION_HI[j] - ACTION_LO[j])
        cov.append(span)
    cov = np.array(cov)
    lines.append(f"Action coverage (span/bounds): synergy {cov[0:8].min():.2f}..{cov[0:8].max():.2f}, "
                 f"stiffness {cov[8:16].min():.2f}..{cov[8:16].max():.2f}, "
                 f"damping {cov[16:24].min():.2f}..{cov[16:24].max():.2f}, "
                 f"cpg_phase {cov[24]:.2f}, foot_place {cov[25]:.2f}/{cov[26]:.2f}.")
    lines.append(f"Target variation: vx std {target_vx.std():.3f}, height "
                 f"{obs[:, 59].min():.2f}..{obs[:, 59].max():.2f}.")

    # next_state consistency within episodes
    bad = 0
    total = 0
    for i in range(len(lens)):
        seg_obs = obs[bounds[i]:bounds[i + 1]]
        seg_nxt = nxt[bounds[i]:bounds[i + 1]]
        expect = np.concatenate([seg_obs[1:, a:b] for a, b in NEXT_SLICES], axis=1) \
            if len(seg_obs) > 1 else np.zeros((0, 39))
        if len(expect):
            bad += int(np.sum(np.abs(expect - seg_nxt[:-1]) > 1e-5))
            total += expect.size
    lines.append(f"next_state[t] == state fields of obs[t+1] within episodes: "
                 f"{total - bad}/{total} values match.")

    verdict = []
    if vx.mean() <= 0:
        verdict.append("FAIL: mean vx not forward — do not train inverse head")
    if np.abs(obs[:, 38]).max() > 1e-6:
        verdict.append("FAIL: yaw not zeroed")
    if cov.min() < 0.3:
        verdict.append(f"WARN: narrow action coverage min {cov.min():.2f}")
    lines.append("")
    lines.append("Verdict: " + ("; ".join(verdict) if verdict else
                                "no blocking defect found by these checks; "
                                "forward-head Stage-3 training may proceed "
                                "once a torch environment exists (inverse "
                                "weight 0 on babbling)."))
    out = path.with_name(path.stem + "_audit.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
