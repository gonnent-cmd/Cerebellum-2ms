"""Stage 2 baseline: stable static posture on the example biped.

Body shape comes from the MJCF (Stage 1 inventory); this script asks
the Stage 2 question: with only the spinal PD hold (alpha = 0, no
learned model, no CPG gait), how long does the body stand still, and
which stiffness/damping settings stand longest? That is the baseline
the learned cerebellar corrections must beat, and the gain sweep is
the first algorithm-optimisation loop of the ladder.

Standing = torso height >= 0.5 m and |roll|, |pitch| <= 0.6 rad
(same fall criteria as sim/mujoco_sim.py). Also reports roll/pitch
RMS and CoM margin to the support polygon while standing.

Run: .venv-mujoco/bin/python scripts/stage2_static_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.g1_sim import G1Sim
from sim.mujoco_sim import MuJoCoBipedSim, _quat_to_rpy  # noqa: E402

import os
BODY = os.environ.get("STAGE2_BODY", "biped")
SimClass = G1Sim if BODY == "g1" else MuJoCoBipedSim
SUPPORT = (-0.055, 0.125, -0.1535, 0.1535) if BODY == "g1" else (-0.10, 0.14, -0.155, 0.155)
OUT_PREFIX = "stage2_g1" if BODY == "g1" else "stage2"

MAX_SECONDS = 60.0
DT = 0.002


def stand_trial(stiffness: float, damping: float, seed: int) -> dict:
    sim = SimClass(seed=seed, max_steps=int(MAX_SECONDS / DT))
    sim.reset()
    hold = np.zeros(27, dtype=np.float32)
    hold[0:8] = 0.5            # synergy neutral -> zero joint correction
    hold[8:16] = stiffness
    hold[16:24] = damping
    rolls, pitches, margins = [], [], []
    steps = 0
    fallen = False
    for steps in range(1, int(MAX_SECONDS / DT) + 1):
        sim._apply_action(hold, advance_phase=False, cpg_scale=0.0)
        quat = sim.data.xquat[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None))]
        rpy = _quat_to_rpy(*[float(v) for v in quat])
        torso_z = float(sim.data.xpos[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None)), 2])
        if steps % 10 == 0:  # sample every 20 ms
            rolls.append(float(rpy[0]))
            pitches.append(float(rpy[1]))
            com = sim.data.subtree_com[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None))]
            # support polygon from Stage 1 profile (nominal feet)
            margins.append(min(com[0] - SUPPORT[0], SUPPORT[1] - com[0],
                               com[1] - SUPPORT[2], SUPPORT[3] - com[1]))
        if abs(rpy[0]) > 0.6 or abs(rpy[1]) > 0.6 or torso_z < 0.5:
            fallen = True
            break
    return {
        "stiffness": stiffness,
        "damping": damping,
        "seed": seed,
        "stood_s": round(steps * DT, 2),
        "fallen": fallen,
        "roll_rms_rad": round(float(np.sqrt(np.mean(np.square(rolls)))), 4) if rolls else None,
        "pitch_rms_rad": round(float(np.sqrt(np.mean(np.square(pitches)))), 4) if pitches else None,
        "com_margin_min_m": round(float(np.min(margins)), 4) if margins else None,
    }


def main():
    results = []
    for stiffness in (0.5, 1.0, 1.5, 2.0):
        for damping in (0.5, 1.0, 1.5, 2.0):
            trials = [stand_trial(stiffness, damping, seed) for seed in range(3)]
            results.append({
                "stiffness": stiffness,
                "damping": damping,
                "mean_stood_s": round(float(np.mean([t["stood_s"] for t in trials])), 2),
                "min_stood_s": min(t["stood_s"] for t in trials),
                "trials": trials,
            })
            print(f"stiffness {stiffness} damping {damping}: "
                  f"mean {results[-1]['mean_stood_s']}s min {results[-1]['min_stood_s']}s")
    best = max(results, key=lambda r: (r["min_stood_s"], r["mean_stood_s"]))
    out = {
        "stage": 2,
        "body": BODY,
        "controller": "spinal PD hold only, alpha=0, cpg_scale=0, synergy neutral",
        "max_seconds": MAX_SECONDS,
        "grid": results,
        "best": {"stiffness": best["stiffness"], "damping": best["damping"],
                 "mean_stood_s": best["mean_stood_s"], "min_stood_s": best["min_stood_s"]},
    }
    out_json = ROOT / "data" / f"{OUT_PREFIX}_static_baseline.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    lines = [
        f"# Stage 2 static-posture baseline ({BODY}, spinal PD hold, α=0)",
        "",
        f"Grid: stiffness × damping in {{0.5, 1.0, 1.5, 2.0}}, 3 seeds each, "
        f"cap {MAX_SECONDS:.0f} s. Fall = |roll| or |pitch| > 0.6 rad or torso < 0.5 m.",
        "",
        "| stiffness | damping | mean stood (s) | min stood (s) |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['stiffness']} | {r['damping']} | {r['mean_stood_s']} | {r['min_stood_s']} |")
    lines += [
        "",
        f"Best cell: stiffness {best['stiffness']}, damping {best['damping']} "
        f"(mean {best['mean_stood_s']} s, min {best['min_stood_s']} s).",
        "",
        "This is the α=0 spinal baseline. Stage 2 completes when the "
        "learned corrections hold a stable static posture to the agreed "
        "gate (proposed: 60 s, roll/pitch RMS < 0.02 rad, CoM margin "
        "> 0 throughout, then the same under small pushes) — not when "
        "this baseline happens to stand.",
    ]
    out_md = ROOT / "data" / f"{OUT_PREFIX}_static_baseline.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"best: stiffness {best['stiffness']} damping {best['damping']} "
          f"mean {best['mean_stood_s']}s min {best['min_stood_s']}s")
    print(f"wrote {out_json}\nwrote {out_md}")


if __name__ == "__main__":
    main()
