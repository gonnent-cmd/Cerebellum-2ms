"""Stage 2 push recovery: static posture under external force.

The undisturbed standing baseline (stage2_static_baseline.py) stands
the full 60 s at every gain cell -- undisturbed statics do not
discriminate. This script applies a horizontal push to the torso
(0.2 s, four directions, increasing force) under the spinal PD hold
only (alpha = 0) and records whether the body recovers or falls.
That recovery envelope is the Stage 2 baseline the learned
corrections must widen.

Run: .venv-mujoco/bin/python scripts/stage2_push_recovery.py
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

DT = 0.002
PUSH_START_S = 1.0
PUSH_DURATION_S = 0.2
TRIAL_S = 6.0
DIRECTIONS = {"+x (forward)": (1.0, 0.0), "-x (backward)": (-1.0, 0.0),
              "+y (left)": (0.0, 1.0), "-y (right)": (0.0, -1.0)}


def push_trial(stiffness, damping, force_n, direction, seed=0):
    sim = SimClass(seed=seed, max_steps=int(TRIAL_S / DT))
    sim.reset()
    hold = np.zeros(27, dtype=np.float32)
    hold[0:8] = 0.5
    hold[8:16] = stiffness
    hold[16:24] = damping
    dx, dy = DIRECTIONS[direction]
    max_tilt = 0.0
    fallen_at = None
    for step in range(1, int(TRIAL_S / DT) + 1):
        t = step * DT
        if PUSH_START_S <= t < PUSH_START_S + PUSH_DURATION_S:
            sim.data.xfrc_applied[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None)), 0:3] = [force_n * dx, force_n * dy, 0.0]
        else:
            sim.data.xfrc_applied[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None)), 0:3] = 0.0
        sim._apply_action(hold, advance_phase=False, cpg_scale=0.0)
        quat = sim.data.xquat[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None))]
        rpy = _quat_to_rpy(*[float(v) for v in quat])
        torso_z = float(sim.data.xpos[getattr(sim, '_pelvis_id', getattr(sim, '_torso_id', None)), 2])
        max_tilt = max(max_tilt, abs(float(rpy[0])), abs(float(rpy[1])))
        if abs(rpy[0]) > 0.6 or abs(rpy[1]) > 0.6 or torso_z < 0.5:
            fallen_at = round(t, 2)
            break
    return {"force_n": force_n, "direction": direction,
            "recovered": fallen_at is None, "fallen_at_s": fallen_at,
            "max_tilt_rad": round(max_tilt, 4)}


def main():
    gain_cells = [(0.5, 0.5), (1.0, 1.0), (2.0, 0.5), (2.0, 2.0)]
    forces = [50, 100, 150, 200, 250, 300, 400]
    results = []
    for stiffness, damping in gain_cells:
        for direction in DIRECTIONS:
            trials = [push_trial(stiffness, damping, f, direction) for f in forces]
            recovered = [t["force_n"] for t in trials if t["recovered"]]
            results.append({
                "stiffness": stiffness, "damping": damping, "direction": direction,
                "max_recovered_force_n": max(recovered) if recovered else 0,
                "trials": trials,
            })
            print(f"k{stiffness} d{damping} {direction}: "
                  f"max recovered {results[-1]['max_recovered_force_n']} N")
    out = {"stage": 2, "body": BODY,
           "controller": "spinal PD hold only, alpha=0",
           "push": f"horizontal torso force, {PUSH_DURATION_S} s from t={PUSH_START_S} s",
           "results": results}
    out_json = ROOT / "data" / f"{OUT_PREFIX}_push_recovery.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    lines = [
        f"# Stage 2 push-recovery envelope ({BODY}, spinal PD hold, α=0)",
        "",
        f"Horizontal torso push for {PUSH_DURATION_S} s at t={PUSH_START_S} s, "
        "trial 6 s. Recovered = no fall (|roll|/|pitch| ≤ 0.6 rad, torso ≥ 0.5 m).",
        "",
        "| stiffness | damping | direction | max recovered force (N) |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['stiffness']} | {r['damping']} | {r['direction']} "
                     f"| {r['max_recovered_force_n']} |")
    lines += ["",
              "Undisturbed standing stands 60 s at every gain cell "
              "(static baseline report); this push envelope is the "
              "discriminating Stage 2 baseline. Learned corrections "
              "must widen it, especially in the weakest direction."]
    out_md = ROOT / "data" / f"{OUT_PREFIX}_push_recovery.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json}\nwrote {out_md}")


if __name__ == "__main__":
    main()
