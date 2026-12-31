"""Motion-state alpha false-decay probe (diagnostic only).

2026-12-27 evening. Integration part 2 found prediction error in CPG
motion segments runs 2-3x standing, 4.6-6.0% of ticks over the 0.5
threshold. That alone does not say how far alpha actually falls: alpha
decays per bad tick (tau 30 ms) and only recovers after 25 consecutive
good ticks, so clustering of bad ticks decides severity.

Re-runs the exact part-2 trials (consumed seeds 342/345, CPG group +
obs-only control), captures per-tick prediction error, validates segment
aggregates against data/integration_test_target_switch_2026-12-27.json,
then simulates alpha dynamics offline (cap 0.3, tau 30 ms, recover 25
ticks, matching robot_control/inference.py) under:
  - current rule: decay on any tick err > 0.5
  - persistence variants (diagnostic, NOT implemented): decay only on
    3 consecutive bad ticks; 5 bad in last 10; rolling-median(25) > 0.5
No training, final seeds 400-419 untouched, no criterion changed.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/alpha_motion_persistence_probe.py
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
from integration_test_target_switch import SEGMENTS, DT, BASE_PHASE_RATE, RAMP_S, segment_vx  # noqa: E402

THR = 0.5
CAP, TAU_MS, RECOVER = 0.3, 30.0, 25


def run_trial_errs(seed, obs_only=False):
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance
    wrap = load_wrapper(alpha_cap=0.0, initial_alpha=0.0)
    max_ticks = int(10.0 / DT)
    sim = G1Sim(seed=seed, max_steps=max_ticks)
    balance = SpinalBalance()
    sim.target_vx = 0.0
    obs = sim.reset()
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    cpg_scale, com_home_x, phase_action = 0.0, 0.033, -BASE_PHASE_RATE
    errs, fallen = [], False
    for t in range(max_ticks):
        ts = t * DT
        vx = segment_vx(ts)
        sim.target_vx = vx
        k = min(1.0, DT / RAMP_S)
        vx_spinal = 0.0 if obs_only else vx
        cpg_scale += k * ((min(1.0, abs(vx_spinal) / 0.3) if vx_spinal else 0.0) - cpg_scale)
        com_home_x += k * ((0.033 + 0.1 * vx_spinal) - com_home_x)
        phase_action += k * ((np.sign(vx_spinal) * BASE_PHASE_RATE
                              - BASE_PHASE_RATE) - phase_action)
        balance.com_home = np.array([com_home_x, 0.0])
        baseline = NEUTRAL.copy()
        baseline[24] = np.clip(phase_action, -0.05, 0.05)
        out = wrap.step(obs, baseline)
        assert np.allclose(out["action"], baseline)
        errs.append(out["prediction_error"] if math.isfinite(out["prediction_error"]) else np.nan)
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        offsets = balance.offsets(com, (com - prev_com) / DT)
        prev_com = com
        obs, _r, done, info = sim.step(out["action"], extra_q_offset=offsets,
                                       cpg_scale=cpg_scale)
        if info["fallen"]:
            fallen = True
            break
        if done:
            break
    return np.asarray(errs, dtype=float), fallen


def seg_stats(errs):
    out = {}
    for t0, t1, vx in SEGMENTS:
        e = errs[int(t0 / DT):int(t1 / DT)]
        e = e[np.isfinite(e)]
        out[f"{vx:+.2f}@{t0:.0f}s"] = {
            "n": int(len(e)),
            "pred_err_median": round(float(np.median(e)), 4) if len(e) else None,
            "pred_err_over_0p5_frac": round(float(np.mean(e > THR)), 4) if len(e) else None,
        }
    return out


def bad_mask(errs, rule):
    bad = np.isfinite(errs) & (errs > THR)
    if rule == "current":
        return bad
    if rule == "consec3":
        m = np.zeros_like(bad)
        run = 0
        for i, b in enumerate(bad):
            run = run + 1 if b else 0
            m[i] = run >= 3
        return m
    if rule == "5of10":
        m = np.zeros_like(bad)
        c = np.concatenate([[0], np.cumsum(bad.astype(int))])
        for i in range(len(bad)):
            lo = max(0, i - 9)
            m[i] = (c[i + 1] - c[lo]) >= 5
        return m
    if rule == "rollmed25":
        m = np.zeros_like(bad)
        for i in range(len(errs)):
            w = errs[max(0, i - 24):i + 1]
            w = w[np.isfinite(w)]
            m[i] = len(w) >= 13 and np.median(w) > THR
        return m
    raise ValueError(rule)


def simulate_alpha(decay_mask):
    """Exact inference.py dynamics: decay resets good-tick counter;
    recovery +dt/tau per tick once good_ticks >= recover."""
    alpha, good, traj = CAP, 0, np.empty(len(decay_mask))
    for i, d in enumerate(decay_mask):
        if d:
            alpha *= math.exp(-2.0 / TAU_MS)
            good = 0
        else:
            good += 1
            if good >= RECOVER:
                alpha = min(CAP, alpha + 2.0 / TAU_MS)
        traj[i] = alpha
    return traj


def alpha_report(errs):
    rep = {}
    for rule in ("current", "consec3", "5of10", "rollmed25"):
        mask = bad_mask(errs, rule)
        traj = simulate_alpha(mask)
        per_seg = {}
        for t0, t1, vx in SEGMENTS:
            a = traj[int(t0 / DT):int(t1 / DT)]
            if len(a):
                per_seg[f"{vx:+.2f}@{t0:.0f}s"] = {
                    "alpha_min": round(float(a.min()), 4),
                    "frac_alpha_lt_0p15": round(float(np.mean(a < 0.15)), 4),
                    "frac_alpha_lt_0p2": round(float(np.mean(a < 0.2)), 4),
                }
        below = np.flatnonzero(traj < 0.15)
        rep[rule] = {
            "first_tick_alpha_lt_0p15": int(below[0]) if len(below) else None,
            "decay_ticks": int(mask.sum()),
            "alpha_min": round(float(traj.min()), 4),
            "frac_alpha_lt_0p15": round(float(np.mean(traj < 0.15)), 4),
            "frac_alpha_lt_0p2": round(float(np.mean(traj < 0.2)), 4),
            "per_segment": per_seg,
        }
    # clustering of raw bad ticks
    bad_idx = np.flatnonzero(np.isfinite(errs) & (errs > THR))
    if len(bad_idx) > 1:
        gaps = np.diff(bad_idx)
        rep["bad_tick_clustering"] = {
            "bad_ticks": int(len(bad_idx)),
            "gap_median_ticks": float(np.median(gaps)),
            "frac_gaps_lt_25": round(float(np.mean(gaps < RECOVER)), 4),
            "longest_consecutive_bad": int(max(
                len(list(g)) for _, g in
                __import__("itertools").groupby(np.diff(bad_idx), lambda x: x == 1)
                if _)) + 1 if np.any(np.diff(bad_idx) == 1) else 1,
        }
    else:
        rep["bad_tick_clustering"] = {"bad_ticks": int(len(bad_idx))}
    return rep


def main():
    t0 = time.time()
    ref = json.loads((ROOT / "data/integration_test_target_switch_2026-12-27.json").read_text())
    ref_by = {(t["seed"], t["obs_only_control"]): t for t in ref["trials"]}
    trials, validation = [], []
    for seed in (342, 345):
        for obs_only in (False, True):
            errs, fallen = run_trial_errs(seed, obs_only)
            got = seg_stats(errs)
            want = ref_by[(seed, obs_only)]["segments"]
            ok = all(got[k]["n"] == want[k]["n"]
                     and (want[k]["n"] == 0
                          or (got[k]["pred_err_median"] == want[k]["pred_err_median"]
                              and got[k]["pred_err_over_0p5_frac"]
                              == want[k]["pred_err_over_0p5_frac"]))
                     for k in want)
            validation.append({"seed": seed, "obs_only_control": obs_only,
                               "aggregates_match_part2": bool(ok),
                               "fallen": bool(fallen),
                               "fallen_matches": bool(fallen == ref_by[(seed, obs_only)]["fallen"])})
            trials.append({"seed": seed, "obs_only_control": obs_only,
                           "fallen": bool(fallen), "ticks": int(len(errs)),
                           "segments": got, "alpha": alpha_report(errs)})
            print(seed, obs_only, "match", ok, "fallen", fallen,
                  "alpha_min_current", trials[-1]["alpha"]["current"]["alpha_min"],
                  flush=True)
    result = {
        "test": "alpha motion false-decay / persistence probe, diagnostic only",
        "date": "2026-12-27",
        "note": "consumed seeds 342/345; final seeds 400-419 untouched; "
                "alpha simulated offline on shadow err series (no feedback "
                "into issued action); persistence variants not implemented",
        "alpha_params": {"cap": CAP, "tau_ms": TAU_MS, "recover_ticks": RECOVER,
                         "threshold": THR},
        "validation_vs_part2": validation,
        "trials": trials,
        "wall_s": round(time.time() - t0, 1),
    }
    out = ROOT / "data/alpha_motion_persistence_probe_2026-12-27.json"
    out.write_text(json.dumps(result, indent=2))
    print("wall_s", result["wall_s"], "->", out)


if __name__ == "__main__":
    main()
