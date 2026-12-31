"""End-to-end integration test, part 1: shadow baseline (2026-12-26).

Follows gain's release order (audits -> integration test -> optimise
-> GitHub). This part does not depend on the v6 decision and does not
touch final seeds 400-419; it uses consumed selection seeds 340/341
as diagnostics only.

What is wired together, per 2 ms tick, batch 1 (the real runtime
shape, not the batched training evaluator):
  cortex target (stand, target_vx=0) in obs -> RealTimeCerebellum
  (5.7M v3 checkpoint, alpha_cap=0 shadow: issued action is always
  the spinal baseline, model only predicts) -> spinal balance offsets
  (extra_q_offset, veto path) -> G1 MuJoCo step.
Recorded: falls/tilt, forward prediction error (default 0.5 threshold
crossing rate), per-tick model latency on this VM (diagnostic only;
the 2 ms budget is for the quantised model on an onboard accelerator).

Fault injection (separate wrapper instance, alpha_cap=initial=0.3,
pred_error_threshold=inf to isolate the timeout/illegal mechanics
from the soft prediction-error signal): 50 timeout ticks, NaN obs,
out-of-range obs, then recovery. Checks alpha decays as
exp(-dt/tau), action returns the spinal baseline exactly during
faults, no NaN action is ever issued, and alpha recovers toward the
cap only after recover_ticks good ticks.

The residual (theta) version is NOT tested here: v5 was not
promoted, so integrating it would pre-empt the v6 decision.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/integration_test_shadow.py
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

DT = 0.002
CKPT = "checkpoints/g1_mid_stage3_v3_best.pt"
NEUTRAL = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8 + [0.0] * 3,
                   dtype=np.float32)
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0),
              "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def load_wrapper(alpha_cap, initial_alpha, pred_threshold=0.5):
    import torch
    from robot_control.data import Normalizer
    from robot_control.inference import RealTimeCerebellum
    from robot_control.model import CerebellarControlModel
    # threads=1: batch-1 tick; threads=2 caused ~30 ms p99 spikes
    # (latency_optim_probe.py, 2026-12-26). Morning run used 2.
    torch.set_num_threads(1)
    ckpt = torch.load(ROOT / CKPT, map_location="cpu", weights_only=False)
    model = CerebellarControlModel(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    n = ckpt["normalizer"]
    return RealTimeCerebellum(
        model,
        normalizer_obs=Normalizer(np.asarray(n["obs_mean"]),
                                  np.asarray(n["obs_std"])),
        normalizer_next=Normalizer(np.asarray(n["next_mean"]),
                                   np.asarray(n["next_std"])),
        alpha_cap=alpha_cap, initial_alpha=initial_alpha,
        pred_error_threshold=pred_threshold)


def run_trial(name, seed, trial_s, push=None):
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance
    wrap = load_wrapper(alpha_cap=0.0, initial_alpha=0.0)
    max_ticks = int(trial_s / DT)
    sim = G1Sim(seed=seed, max_steps=max_ticks)
    sim.target_vx = 0.0
    balance = SpinalBalance()
    obs = sim.reset()
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    errs, lat_ms, tilts = [], [], []
    fallen, ticks_alive = False, max_ticks
    for t in range(max_ticks):
        out = wrap.step(obs, NEUTRAL)
        assert np.all(np.isfinite(out["action"]))
        assert np.allclose(out["action"], NEUTRAL), "shadow must issue baseline"
        if math.isfinite(out["prediction_error"]):
            errs.append(out["prediction_error"])
        if "model_step_ms" in out:
            lat_ms.append(out["model_step_ms"])
        ts = t * DT
        if push and 1.0 <= ts < 1.2:
            dx, dy = DIRECTIONS[push[0]]
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = \
                [push[1] * dx, push[1] * dy, 0.0]
        else:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        offsets = balance.offsets(com, (com - prev_com) / DT)
        prev_com = com
        obs, _r, done, info = sim.step(out["action"],
                                       extra_q_offset=offsets,
                                       cpg_scale=0.0)
        tilts.append(max(abs(float(obs[36])), abs(float(obs[37]))))
        if info["fallen"]:
            fallen, ticks_alive = True, t + 1
            break
        if done:
            ticks_alive = t + 1
            break
    errs, lat_ms = np.array(errs), np.array(lat_ms)
    return {
        "name": name, "seed": seed, "trial_s": trial_s,
        "push": list(push) if push else None,
        "fallen": fallen, "ticks_alive": ticks_alive,
        "max_tilt_rad": round(float(np.max(tilts)), 4),
        "pred_err_median": round(float(np.median(errs)), 4),
        "pred_err_p95": round(float(np.percentile(errs, 95)), 4),
        "pred_err_over_0p5_frac": round(float(np.mean(errs > 0.5)), 4),
        "model_step_ms_median": round(float(np.median(lat_ms)), 3),
        "model_step_ms_p95": round(float(np.percentile(lat_ms, 95)), 3),
    }


def fault_injection():
    from sim.g1_sim import G1Sim
    sim = G1Sim(seed=340, max_steps=10)
    obs = sim.reset()
    wrap = load_wrapper(alpha_cap=0.3, initial_alpha=0.3,
                        pred_threshold=float("inf"))
    checks = {}
    # 50 timeout ticks (100 ms): alpha = 0.3 * exp(-100/30)
    for _ in range(50):
        out = wrap.step(obs, NEUTRAL, timed_out=True)
    checks["alpha_after_50_timeout_ticks"] = round(out["alpha"], 5)
    checks["expected"] = round(0.3 * math.exp(-100.0 / 30.0), 5)
    checks["action_is_baseline_during_timeout"] = bool(
        np.allclose(out["action"], NEUTRAL))
    # NaN and out-of-range obs: same decay path, baseline issued
    a0 = wrap.alpha
    bad = obs.copy(); bad[0] = np.nan
    out_nan = wrap.step(bad, NEUTRAL)
    bad2 = obs.copy(); bad2[0] = 99.0
    out_oor = wrap.step(bad2, NEUTRAL)
    checks["nan_obs_decays_and_baseline"] = bool(
        out_nan["alpha"] < a0 and np.allclose(out_nan["action"], NEUTRAL))
    checks["oor_obs_decays_and_baseline"] = bool(
        out_oor["alpha"] < out_nan["alpha"]
        and np.allclose(out_oor["action"], NEUTRAL))
    # Invalid baseline sanitised to neutral, never NaN out
    out_bad_base = wrap.step(obs, np.full(27, np.nan, dtype=np.float32))
    checks["nan_baseline_sanitised_finite"] = bool(
        np.all(np.isfinite(out_bad_base["action"])))
    # Recovery: alpha must not rise before recover_ticks good ticks,
    # then rises toward (never above) the 0.3 cap.
    wrap.alpha = 0.01
    wrap._good_ticks = 0
    alphas = [wrap.step(obs, NEUTRAL)["alpha"] for _ in range(200)]
    checks["no_recovery_before_25_good_ticks"] = bool(
        all(a <= 0.01 + 1e-9 for a in alphas[:24]))
    checks["recovers_toward_cap"] = bool(alphas[-1] > 0.29)
    checks["never_above_cap"] = bool(max(alphas) <= 0.3 + 1e-9)
    checks["all_pass"] = bool(
        abs(checks["alpha_after_50_timeout_ticks"] - checks["expected"]) < 1e-4
        and all(v for k, v in checks.items()
                if isinstance(v, bool)))
    return checks


def main():
    t0 = time.time()
    trials = [run_trial("stand_10s", 340, 10.0),
              run_trial("stand_10s", 342, 10.0),
              run_trial("stand_10s", 345, 10.0)]
    for d in DIRECTIONS:
        trials.append(run_trial(f"guard_{d}_50N_7s", 341, 7.0,
                                push=(d, 50.0)))
        print(trials[-1], flush=True)
    faults = fault_injection()
    result = {
        "test": "integration part 1: shadow baseline, batch-1 runtime shape",
        "date": "2026-12-26", "checkpoint": CKPT,
        "seeds_note": "consumed selection seeds 340/341, diagnostic only; "
                      "final seeds 400-419 untouched",
        "trials": trials, "fault_injection": faults,
        "wall_s": round(time.time() - t0, 1),
        "latency_note": "this VM, fp32, batch 1; 2 ms budget is for the "
                        "quantised model on an onboard accelerator",
    }
    out = ROOT / "data/integration_test_shadow_2026-12-26.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
