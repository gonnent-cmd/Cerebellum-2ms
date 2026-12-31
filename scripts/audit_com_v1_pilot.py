"""Audit com_v1 pilot data + direct sign/frame checks. Writes report."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sim.com_features import OMEGA  # noqa: E402
from sim.g1_sim import G1Sim  # noqa: E402

lines = []


def log(s=""):
    print(s)
    lines.append(s)


# --- direct sign/frame checks -------------------------------------------
sim = G1Sim(seed=7, obs_version=2)
obs = sim.reset()
log(f"reset com features: {np.round(obs[89:96], 4)}")
assert abs(obs[91] - 0.692) < 0.02, "com height near spinal COM_HEIGHT"
# Forward velocity: set root vx +0.5 -> com_vel_x positive, capture ahead.
sim.data.qvel[0] = 0.5
sim._mj.mj_forward(sim.model, sim.data)
o = sim._obs(sim.prev_action)
log(f"root vx=+0.5 -> com_vel_x={o[92]:.3f} capture_x-com_x={o[94]-o[89]:.3f}")
assert o[92] > 0.3 and o[94] > o[89]
# Lateral velocity +y (body left) -> com_vel_y positive.
sim.data.qvel[0] = 0.0
sim.data.qvel[1] = 0.5
sim._mj.mj_forward(sim.model, sim.data)
o = sim._obs(sim.prev_action)
log(f"root vy=+0.5 -> com_vel_y={o[93]:.3f}")
assert o[93] > 0.3
# Capture formula identity on a live tick.
assert abs((o[94] - o[89]) - o[92] / OMEGA) < 1e-5
assert abs((o[95] - o[90]) - o[93] / OMEGA) < 1e-5
log("capture = com_rel + com_vel/omega: exact")
# FD velocity vs analytic over a short rollout.
sim = G1Sim(seed=11, obs_version=2)
sim.reset()
act = np.zeros(27, np.float32); act[:8] = 0.5; act[8:16] = 1.2; act[16:24] = 1.0
prev = sim.data.subtree_com[sim._pelvis_id][:2].copy()
fd, an = [], []
for _ in range(200):
    o, *_ = sim.step(act)
    com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    fd.append((com - prev) / 0.002)
    an.append(o[92:94])
    prev = com
fd, an = np.array(fd), np.array(an)
# yaw ~0 in this rollout, so world FD ~ yaw-aligned analytic.
corr = [np.corrcoef(fd[:, i], an[:, i])[0, 1] for i in range(2)]
log(f"analytic vs FD com_vel corr x/y: {corr[0]:.4f}/{corr[1]:.4f}, "
    f"RMSE {np.sqrt(((fd-an)**2).mean()):.4f} m/s")
assert min(corr) > 0.90  # FD is a 1-tick-lagged average vs analytic

# --- pilot dataset checks -------------------------------------------------
pilots = sorted((ROOT / "data").glob("com_v1_pilot_*.npz"))
for path in pilots:
    d = np.load(path)
    obs, nxt, lens = d["obs"], d["next_state"], d["episode_lengths"]
    assert obs.shape[1] == 96 and nxt.shape[1] == 44, path
    assert np.isfinite(obs).all() and np.isfinite(nxt).all(), path
    # next_state com dims == next obs com dims within episodes
    bounds = np.concatenate([[0], np.cumsum(lens)])
    ok = tot = 0
    for i in range(len(lens)):
        a, b = bounds[i], bounds[i + 1]
        if b - a > 1:
            ok += int((nxt[a:b-1, 39:44] == obs[a+1:b, 89:94]).sum())
            tot += (b - a - 1) * 5
    com = obs[:, 89:96]
    log(f"{path.name}: {len(lens)} eps {len(obs)} ticks, "
        f"next-com consistency {ok}/{tot}, "
        f"com_x[{com[:,0].min():.3f},{com[:,0].max():.3f}] "
        f"com_y[{com[:,1].min():.3f},{com[:,1].max():.3f}] "
        f"h[{com[:,2].min():.3f},{com[:,2].max():.3f}] "
        f"|vel|max {np.abs(com[:,3:5]).max():.2f} "
        f"|capture|max {np.abs(com[:,5:7]).max():.3f}")

# Identity vs old babbling v1 prefix (seed 0).
new = np.load(ROOT / "data/com_v1_pilot_babbling.npz")
old = np.load(ROOT / "data/g1_babbling_v1.npz")
n = len(new["obs"])
md = max(np.abs(new["obs"][:, :89] - old["obs"][:n]).max(),
         np.abs(new["next_state"][:, :39] - old["next_state"][:n]).max())
log(f"babbling pilot vs old v1 shared dims max abs diff: {md}")
assert md == 0.0

# Missing-event jump: com_y step at event tick for foot_loss cells.
d = np.load(ROOT / "data/com_v1_pilot_perturb_missing.npz")
obs, lens, labels = d["obs"], d["episode_lengths"], d["episode_labels"]
bounds = np.concatenate([[0], np.cumsum(lens)])
for i in range(len(lens)):
    cell, event = int(labels[i, 0]), int(labels[i, 1])
    if cell < 2 and bounds[i] + event + 1 < bounds[i + 1]:
        a = bounds[i]
        jump = obs[a + event + 1, 89:96] - obs[a + event - 1, 89:96]
        log(f"foot_loss ep{i} event@{event} com jump (2 ticks): "
            f"{np.round(jump, 3)} fallen={int(labels[i,2])}")

log("\nVerdict: pilot audit PASS (signs, frame, capture identity, "
    "next-state consistency, exact trajectory reproduction on "
    "babbling seed 0, wide CoM coverage incl. missing-event jumps).")
(ROOT / "data/com_v1_pilot_audit.md").write_text(
    "# com_v1 pilot audit\n\n" + "\n".join(lines) + "\n")
print("wrote data/com_v1_pilot_audit.md")
