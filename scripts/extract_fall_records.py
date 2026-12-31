"""Extract fall records from com_v1 sources for later stepping /
Stage-5 training: out-of-support tick, CoM/capture window, tilt and
angular velocity, support margin, fall direction, landing proxy.
Support rect approx (rel centre): x[-0.055,0.125] y[-0.1535,0.1535]
from Stage-1 profile (sim/spinal_balance SUPPORT, centre-shifted).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["g1_babbling_v1_com_v1", "g1_stage3_curriculum_v1_com_v1",
           "g1_babbling_v2_com_v1", "g1_stage3_curriculum_v2_com_v1",
           "g1_phase3_push_v1_com_v1", "g1_phase3_initstate_v1_com_v1",
           "g1_phase3_domain_v1_com_v1", "g1_phase3_curriculum_v1_com_v1",
           "g1_phase3_target_v1_com_v1", "g1_com_perturb_mass_v1",
           "g1_com_perturb_passive_v1", "g1_com_perturb_missing_v1",
           "g1_com_posture_v1"]
RECT = np.array([[-0.055, 0.125], [-0.1535, 0.1535]])


def margin(capture_xy):
    return float(min(capture_xy[0] - RECT[0, 0], RECT[0, 1] - capture_xy[0],
                     capture_xy[1] - RECT[1, 0], RECT[1, 1] - capture_xy[1]))


records, windows = [], []
for name in SOURCES:
    d = np.load(ROOT / "data" / f"{name}.npz")
    obs, lens = d["obs"], np.asarray(d["episode_lengths"], np.int64)
    bounds = np.concatenate([[0], np.cumsum(lens)])
    for i in range(len(lens)):
        a, b = bounds[i], bounds[i + 1]
        ep = obs[a:b]
        tilt = np.maximum(np.abs(ep[:, 36]), np.abs(ep[:, 37]))
        fallen = lens[i] < 1000 and tilt[-1] > 0.55
        if not fallen:
            continue
        capture = ep[:, 94:96]
        margins = np.array([margin(c) for c in capture])
        out_ticks = np.where(margins < 0)[0]
        out_tick = int(out_ticks[0]) if len(out_ticks) else -1
        direction = int(np.argmax([ep[-1, 37], -ep[-1, 37],
                                   ep[-1, 36], -ep[-1, 36]]))  # fwd/back/L/R
        records.append([name, i, int(lens[i]), out_tick, direction,
                        float(margins.min()), float(ep[-1, 89]),
                        float(ep[-1, 90]), float(ep[-1, 91]),
                        float(np.abs(ep[:, 42:45]).max())])
        lo = max(0, (out_tick if out_tick >= 0 else len(ep)) - 100)
        win = ep[lo:lo + 200, 89:96]
        pad = np.zeros((200 - len(win), 7), np.float32)
        windows.append(np.concatenate([win, pad]).astype(np.float32))
np.savez_compressed(
    ROOT / "data/com_v1_fall_records.npz",
    records=np.array([[r[1], r[2], r[3], r[4]] for r in records]),
    sources=np.array([r[0] for r in records]),
    scalars=np.array([r[5:] for r in records], dtype=np.float64),
    com_windows=np.stack(windows) if windows else np.zeros((0, 200, 7)))
summary = {"fallen_episodes": len(records),
           "with_out_of_support_tick": int(sum(r[3] >= 0 for r in records))}
(ROOT / "data/com_v1_fall_records_summary.json").write_text(
    json.dumps(summary, indent=2))
print(summary)
