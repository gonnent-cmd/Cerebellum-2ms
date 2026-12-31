"""End-to-end integration test, part 2: cortex target switching.

2026-12-27. Follows gain's release order (audits -> integration test
-> optimise -> GitHub) and part 1 (shadow baseline, standing target
only). This part does not depend on the v6 decision: zero-residual
spinal baseline + 5.7M forward shadow (alpha_cap=0), no training,
final seeds 400-419 untouched; consumed seeds 342/345 (both stood
10 s in part 1) as diagnostics only.

Question: cortex issues target vectors at 5-10 Hz; when the target
changes mid-episode, does the forward prediction error (the health
signal behind alpha decay) false-alarm on a routine target change,
and does the spinal baseline (CPG + balance, as in phase-3 target
collection) stay upright through the switch?

Schedule per 10 s trial: target_vx 0 (0-2 s) -> +0.15 (2-4 s) ->
0 (4-6 s) -> -0.15 (6-8 s) -> 0 (8-10 s). Baseline action is
NEUTRAL with action[24] set so net CPG phase rate follows target
sign (collect_phase3_target.py convention); cpg_scale and the
balance CoM-home lean ramp smoothly (0.5 s) toward each segment's
values instead of jumping. Target enters obs[56] via sim.target_vx.

Recorded per segment and in the 250 ms window after each switch:
falls, max tilt, achieved vx (obs[39] mean), prediction-error
median/p95/fraction over the 0.5 threshold. Diagnostic only: no
promotion criterion, nothing here promotes or rejects v5/v6.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/integration_test_target_switch.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from integration_test_shadow import NEUTRAL, load_wrapper  # noqa: E402

DT = 0.002
BASE_PHASE_RATE = 2 * np.pi * 1.2 * DT
SEGMENTS = [(0.0, 2.0, 0.0), (2.0, 4.0, 0.15), (4.0, 6.0, 0.0),
            (6.0, 8.0, -0.15), (8.0, 10.0, 0.0)]
RAMP_S = 0.5


def segment_vx(ts):
    for t0, t1, vx in SEGMENTS:
        if t0 <= ts < t1:
            return vx
    return 0.0


def stats(errs):
    errs = np.asarray(errs, dtype=float)
    if len(errs) == 0:
        return {"n": 0}
    return {"n": int(len(errs)),
            "pred_err_median": round(float(np.median(errs)), 4),
            "pred_err_p95": round(float(np.percentile(errs, 95)), 4),
            "pred_err_over_0p5_frac": round(float(np.mean(errs > 0.5)), 4)}


def run_trial(seed, obs_only=False):
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance
    wrap = load_wrapper(alpha_cap=0.0, initial_alpha=0.0)
    max_ticks = int(10.0 / DT)
    sim = G1Sim(seed=seed, max_steps=max_ticks)
    balance = SpinalBalance()
    sim.target_vx = 0.0
    obs = sim.reset()
    assert abs(float(obs[56])) < 1e-6, f"target slice obs[56]={obs[56]}"
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    # smoothed spinal-baseline state
    cpg_scale, com_home_x, phase_action = 0.0, 0.033, -BASE_PHASE_RATE
    seg_errs = {f"{vx:+.2f}@{t0:.0f}s": [] for t0, _, vx in SEGMENTS}
    seg_vx, seg_tilt = {k: [] for k in seg_errs}, {k: 0.0 for k in seg_errs}
    switch_errs = {f"switch@{t0:.0f}s": [] for t0, _, _ in SEGMENTS[1:]}
    fallen, ticks_alive, lat_ms = False, max_ticks, []
    for t in range(max_ticks):
        ts = t * DT
        vx = segment_vx(ts)
        sim.target_vx = vx  # cortex target into obs[56] next _obs()
        # ramp spinal baseline toward this segment's values
        k = min(1.0, DT / RAMP_S)
        if obs_only:
            vx_spinal = 0.0  # target changes in obs only; spinal stays standing
        else:
            vx_spinal = vx
        cpg_scale += k * ((min(1.0, abs(vx_spinal) / 0.3) if vx_spinal else 0.0) - cpg_scale)
        com_home_x += k * ((0.033 + 0.1 * vx_spinal) - com_home_x)
        phase_action += k * ((np.sign(vx_spinal) * BASE_PHASE_RATE
                              - BASE_PHASE_RATE) - phase_action)
        balance.com_home = np.array([com_home_x, 0.0])
        baseline = NEUTRAL.copy()
        baseline[24] = np.clip(phase_action, -0.05, 0.05)
        out = wrap.step(obs, baseline)
        assert np.all(np.isfinite(out["action"]))
        assert np.allclose(out["action"], baseline), "shadow must issue baseline"
        if "model_step_ms" in out:
            lat_ms.append(out["model_step_ms"])
        seg_key = next(f"{v:+.2f}@{t0:.0f}s" for t0, t1, v in SEGMENTS
                       if t0 <= ts < t1)
        if math.isfinite(out["prediction_error"]):
            seg_errs[seg_key].append(out["prediction_error"])
            for t0, _, _ in SEGMENTS[1:]:
                if t0 <= ts < t0 + 0.25:
                    switch_errs[f"switch@{t0:.0f}s"].append(
                        out["prediction_error"])
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        offsets = balance.offsets(com, (com - prev_com) / DT)
        prev_com = com
        obs, _r, done, info = sim.step(out["action"],
                                       extra_q_offset=offsets,
                                       cpg_scale=cpg_scale)
        seg_vx[seg_key].append(float(obs[39]))
        seg_tilt[seg_key] = max(seg_tilt[seg_key],
                                abs(float(obs[36])), abs(float(obs[37])))
        if info["fallen"]:
            fallen, ticks_alive = True, t + 1
            break
        if done:
            ticks_alive = t + 1
            break
    segments = {}
    for key in seg_errs:
        segments[key] = {**stats(seg_errs[key]),
                         "achieved_vx_mean": round(float(np.mean(seg_vx[key])), 4)
                         if seg_vx[key] else None,
                         "max_tilt_rad": round(seg_tilt[key], 4)}
    return {"seed": seed, "obs_only_control": obs_only, "fallen": fallen, "ticks_alive": ticks_alive,
            "segments": segments,
            "switch_windows_250ms": {k: stats(v)
                                     for k, v in switch_errs.items()},
            "model_step_ms_median": round(float(np.median(lat_ms)), 3),
            "model_step_ms_p95": round(float(np.percentile(lat_ms, 95)), 3)}


def main():
    t0 = time.time()
    trials = []
    for seed in (342, 345):
        trials.append(run_trial(seed))
        print(json.dumps(trials[-1], indent=2), flush=True)
    # Control: same target schedule in obs only, spinal stays standing.
    # Isolates the target signal itself from CPG-baseline motion.
    for seed in (342, 345):
        trials.append(run_trial(seed, obs_only=True))
        print(json.dumps(trials[-1], indent=2), flush=True)
    result = {
        "test": "integration part 2: cortex target switching, shadow",
        "date": "2026-12-27",
        "checkpoint": "checkpoints/g1_mid_stage3_v3_best.pt",
        "seeds_note": "consumed seeds 342/345, diagnostic only; "
                      "final seeds 400-419 untouched",
        "schedule": "target_vx 0 -> +0.15 -> 0 -> -0.15 -> 0, 2 s each",
        "trials": trials,
        "wall_s": round(time.time() - t0, 1),
        "latency_note": "this VM, fp32, batch 1, single thread; 2 ms "
                        "budget is for the quantised model on an "
                        "onboard accelerator",
    }
    out = ROOT / "data/integration_test_target_switch_2026-12-27.json"
    out.write_text(json.dumps(result, indent=2))
    print("wall_s", result["wall_s"])


if __name__ == "__main__":
    main()
