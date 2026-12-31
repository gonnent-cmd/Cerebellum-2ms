"""Stage 2 push-recovery sweep with the spinal balance controller.

Baseline (PD hold only): ~50 N envelope, backward fails at 50 N
(data/stage2_g1_push_recovery.md). This sweeps ankle/hip gains of
sim/spinal_balance.py and reports the recovered-force envelope per
direction, plus undisturbed standing sanity for the best cell.

Run: .venv-mujoco/bin/python scripts/stage2_balance_sweep.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.g1_sim import G1Sim, _quat_to_rpy  # noqa: E402
from sim.spinal_balance import SpinalBalance  # noqa: E402

DT = 0.002
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0),
              "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
FORCES = [50, 75, 100, 125, 150, 200, 250, 300]


def trial(balance, force_n, direction, seed=0, seconds=6.0):
    sim = G1Sim(seed=seed, max_steps=int(seconds / DT))
    sim.reset()
    hold = np.zeros(27, dtype=np.float32)
    hold[0:8] = 0.5
    hold[8:16] = 1.2
    hold[16:24] = 1.0
    dx, dy = DIRECTIONS[direction]
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    max_tilt = 0.0
    for step in range(1, int(seconds / DT) + 1):
        t = step * DT
        if force_n and 1.0 <= t < 1.2:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = [force_n * dx, force_n * dy, 0.0]
        else:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        com_vel = (com - prev_com) / DT
        prev_com = com
        offsets = balance.offsets(com, com_vel) if balance else None
        sim._apply_action(hold, advance_phase=False, cpg_scale=0.0,
                          extra_q_offset=offsets)
        quat = sim.data.xquat[sim._pelvis_id]
        rpy = _quat_to_rpy(*[float(v) for v in quat])
        max_tilt = max(max_tilt, abs(float(rpy[0])), abs(float(rpy[1])))
        if abs(rpy[0]) > 0.6 or abs(rpy[1]) > 0.6 or \
                float(sim.data.xpos[sim._pelvis_id, 2]) < 0.45:
            return False, round(max_tilt, 4)
    return True, round(max_tilt, 4)


def envelope(balance):
    out = {}
    for direction in DIRECTIONS:
        recovered = [f for f in FORCES if trial(balance, f, direction)[0]]
        out[direction] = max(recovered) if recovered else 0
    return out


def main():
    print("baseline (no balance controller):", envelope(None))
    results = []
    for ankle_gain, hip_gain, crouch in itertools.product(
            [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0]):
        if ankle_gain == 0 and hip_gain == 0:
            continue
        bal = SpinalBalance(ankle_gain=ankle_gain, hip_gain=hip_gain,
                            crouch_gain=crouch)
        env = envelope(bal)
        score = sum(env.values())
        results.append({"ankle_gain": ankle_gain, "hip_gain": hip_gain,
                        "crouch_gain": crouch, "envelope": env, "score": score})
        print(f"ankle {ankle_gain} hip {hip_gain} crouch {crouch}: {env} score {score}")
    results.sort(key=lambda r: -r["score"])
    best = results[0]
    print("best:", best)
    # Standing sanity + crouch variants around best
    for crouch in [0.0, 0.5, 1.0]:
        bal = SpinalBalance(ankle_gain=best["ankle_gain"],
                            hip_gain=best["hip_gain"], crouch_gain=crouch)
        ok, tilt = trial(bal, 0, "+x", seconds=30.0)
        print(f"standing 30s crouch {crouch}: ok={ok} max_tilt={tilt}")
        if crouch:
            print(f"  envelope crouch {crouch}:", envelope(bal))
    out = {"baseline_envelope_n": envelope(None), "sweep": results,
           "best": best}
    (ROOT / "data" / "stage2_g1_balance_sweep.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    lines = [
        "# Stage 2 spinal balance controller — G1 push-recovery sweep",
        "",
        "Controller: capture-point ankle strategy + hip strategy "
        "(`sim/spinal_balance.py`), spinal PD hold α=0, 0.2 s torso push, "
        "6 s trial. Baseline envelope (no controller) in the JSON.",
        "",
        "| ankle gain | hip gain | +x | −x | +y | −y | score |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        e = r["envelope"]
        lines.append(f"| {r['ankle_gain']} | {r['hip_gain']} | {e['+x']} | "
                     f"{e['-x']} | {e['+y']} | {e['-y']} | {r['score']} |")
    lines += ["",
              f"Best cell: ankle {best['ankle_gain']}, hip {best['hip_gain']} "
              f"→ envelope {best['envelope']} N (baseline ≈50 N, backward 0)."]
    (ROOT / "data" / "stage2_g1_balance_sweep.md").write_text(
        "\n".join(lines) + "\n")
    print("wrote data/stage2_g1_balance_sweep.md/.json")


if __name__ == "__main__":
    main()
