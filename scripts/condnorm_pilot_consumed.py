"""Conditional-normalisation pilot on CONSUMED seeds 600-611 (diagnostic).

2026-12-29 afternoon. Purpose: inform gain's pending choice (pre-register
consec+conditional-normalisation combo validation on fresh seeds, vs wait
for v6 direction) with one missing fact: does conditional normalisation
even separate 607-type healthy long bad-runs on data already consumed?
This is a post-hoc pilot, NOT a validation: no fresh seeds, no runtime
change, no training, final 400-419 and v6 reserve 500-511 untouched.
A pass here only justifies spending fresh seeds; it promotes nothing.

Arms declared before running (all consec3 persistence on top):
  A raw        err > 0.5 (must reproduce consec3 validation numbers)
  B motion     z = (err - mu[vx_sign]) / sigma[vx_sign]
  C motion+init z with bins vx_sign x segment-start tilt stratum
               (initial tilt frozen at segment start, per Muse78's
               exogenous-context constraint; never instantaneous margin)
Calibration: cross-fit halves (even seeds calibrate -> odd evaluated and
vice versa), so no seed is evaluated with its own mu/sigma. mu = median,
sigma = 1.4826*MAD over calibration healthy ticks (all segments,
excluding last 1 s before a fall). z threshold set so the stand bin
reproduces err = 0.5: z_thr = (0.5 - mu_stand)/sigma_stand.
Sensitivity: equivalent err threshold capped at 1.0 (2x) for B and C.
Metrics: same healthy-motion alpha metrics as the consec3 prereg
(worst-seed frac alpha<0.15, deficit, pooled), fall lead two-sided
(lead > 1.2 s counts as over-early collapse, per Muse78).

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/condnorm_pilot_consumed.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from alpha_motion_persistence_probe import simulate_alpha, THR, CAP  # noqa: E402
from consec3_prereg_validation import healthy_motion_idx  # noqa: E402
from integration_test_shadow import NEUTRAL, load_wrapper  # noqa: E402
from integration_test_target_switch import SEGMENTS, DT, BASE_PHASE_RATE, RAMP_S, segment_vx  # noqa: E402

SEEDS = list(range(600, 612))


def run_trial_ctx(seed):
    """Same trial as run_trial_errs, also recording per-tick context."""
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
    errs, vx_sign, tilt = [], [], []
    fallen = False
    for t in range(max_ticks):
        ts = t * DT
        vx = segment_vx(ts)
        sim.target_vx = vx
        k = min(1.0, DT / RAMP_S)
        cpg_scale += k * ((min(1.0, abs(vx) / 0.3) if vx else 0.0) - cpg_scale)
        com_home_x += k * ((0.033 + 0.1 * vx) - com_home_x)
        phase_action += k * ((np.sign(vx) * BASE_PHASE_RATE
                              - BASE_PHASE_RATE) - phase_action)
        balance.com_home = np.array([com_home_x, 0.0])
        baseline = NEUTRAL.copy()
        baseline[24] = np.clip(phase_action, -0.05, 0.05)
        out = wrap.step(obs, baseline)
        assert np.allclose(out["action"], baseline)
        errs.append(out["prediction_error"]
                    if math.isfinite(out["prediction_error"]) else np.nan)
        vx_sign.append(int(np.sign(vx)))
        tilt.append(float(np.hypot(obs[36], obs[37])))  # roll, pitch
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
    return (np.asarray(errs), np.asarray(vx_sign), np.asarray(tilt), fallen)


def seg_start_tilt(tilt, n):
    """Frozen initial tilt per tick: tilt at its segment's first tick."""
    out = np.zeros(n)
    for t0, t1, _vx in SEGMENTS:
        lo, hi = int(t0 / DT), min(int(t1 / DT), n)
        if lo < n:
            out[lo:hi] = tilt[lo]
    return out


def healthy_all_idx(n, fallen):
    hi = n - int(1.0 / DT) if fallen else n
    return np.arange(max(0, hi))


def robust_mu_sigma(e):
    e = e[np.isfinite(e)]
    mu = float(np.median(e))
    sigma = float(1.4826 * np.median(np.abs(e - mu)))
    return mu, max(sigma, 1e-6)


def calibrate(trials, cal_seeds, arm):
    """Return {(vx_sign[, stratum]): (mu, sigma)}, z_thr, tilt splits."""
    bins, seg_tilts = {}, {}
    for s in cal_seeds:
        tr = trials[s]
        idx = healthy_all_idx(len(tr["errs"]), tr["fallen"])
        for i in idx:
            key = (int(tr["vx_sign"][i]),)
            bins.setdefault(key, []).append(tr["errs"][i])
            seg_tilts.setdefault(key, []).append(tr["init_tilt"][i])
    splits = {k: float(np.median(v)) for k, v in seg_tilts.items()}
    if arm == "C":
        bins = {}
        for s in cal_seeds:
            tr = trials[s]
            idx = healthy_all_idx(len(tr["errs"]), tr["fallen"])
            for i in idx:
                vx = int(tr["vx_sign"][i])
                stratum = int(tr["init_tilt"][i] > splits[(vx,)])
                bins.setdefault((vx, stratum), []).append(tr["errs"][i])
    stats = {k: robust_mu_sigma(np.asarray(v)) for k, v in bins.items()}
    # stand reference: vx_sign 0 (arm C: low-tilt stratum)
    ref = stats[(0,)] if arm == "B" else stats[(0, 0)]
    z_thr = (THR - ref[0]) / ref[1]
    return stats, z_thr, splits


def bad_mask_arm(tr, arm, stats, z_thr, splits, cap_thr=None):
    errs = tr["errs"]
    if arm == "A":
        return np.isfinite(errs) & (errs > THR)
    thr = np.empty(len(errs))
    for i in range(len(errs)):
        vx = int(tr["vx_sign"][i])
        key = (vx,) if arm == "B" else (vx, int(tr["init_tilt"][i] > splits[(vx,)]))
        mu, sigma = stats[key]
        thr[i] = mu + z_thr * sigma
    if cap_thr is not None:
        thr = np.minimum(thr, cap_thr)
    return np.isfinite(errs) & (errs > thr), thr


def consec3_mask(bad):
    m = np.zeros_like(bad); run = 0
    for i, b in enumerate(bad):
        run = run + 1 if b else 0
        m[i] = run >= 3
    return m


def evaluate(trials, eval_seeds, arm, stats, z_thr, splits, cap_thr=None):
    rows = []
    for s in eval_seeds:
        tr = trials[s]
        if arm == "A":
            bad = bad_mask_arm(tr, arm, stats, z_thr, splits)
        else:
            bad, _thr = bad_mask_arm(tr, arm, stats, z_thr, splits, cap_thr)
        traj = simulate_alpha(consec3_mask(bad))
        hidx = healthy_motion_idx(len(tr["errs"]), tr["fallen"])
        a = traj[hidx] if len(hidx) else np.array([])
        below = np.flatnonzero(traj < 0.15)
        lead = (round((len(tr["errs"]) - 1 - below[0]) * DT * 1000, 1)
                if tr["fallen"] and len(below) else None)
        rows.append({
            "seed": s, "fallen": bool(tr["fallen"]),
            "healthy_motion_ticks": int(len(hidx)),
            "healthy_frac_alpha_lt_0p15":
                round(float((a < 0.15).mean()), 4) if len(a) else None,
            "healthy_alpha_deficit_s":
                round(float(np.maximum(CAP - a, 0).sum() * DT), 4) if len(a) else None,
            "healthy_alpha_min": round(float(a.min()), 4) if len(a) else None,
            "fall_lead_ms": lead,
        })
    return rows


def summarise(rows):
    fracs = [r["healthy_frac_alpha_lt_0p15"] for r in rows
             if r["healthy_frac_alpha_lt_0p15"] is not None]
    defs = [r["healthy_alpha_deficit_s"] for r in rows
            if r["healthy_alpha_deficit_s"] is not None]
    pooled_num = sum((r["healthy_frac_alpha_lt_0p15"] or 0)
                     * r["healthy_motion_ticks"] for r in rows)
    pooled_den = sum(r["healthy_motion_ticks"] for r in rows)
    leads = [r["fall_lead_ms"] for r in rows if r["fall_lead_ms"] is not None]
    falls = sum(1 for r in rows if r["fallen"])
    return {
        "worst_frac_alpha_lt_0p15": max(fracs) if fracs else None,
        "worst_deficit_s": max(defs) if defs else None,
        "pooled_frac_alpha_lt_0p15": round(pooled_num / pooled_den, 4),
        "falls": falls,
        "fall_leads_ms": leads,
        "leads_lt_20ms": sum(1 for x in leads if x < 20),
        "leads_gt_1200ms_overearly": sum(1 for x in leads if x > 1200),
        "falls_with_no_alpha_collapse": falls - len(leads),
    }


def main():
    t0 = time.time()
    trials = {}
    for s in SEEDS:
        errs, vx_sign, tilt, fallen = run_trial_ctx(s)
        trials[s] = {"errs": errs, "vx_sign": vx_sign, "tilt": tilt,
                     "init_tilt": seg_start_tilt(tilt, len(errs)),
                     "fallen": fallen}
        print(s, "fallen", fallen, "ticks", len(errs), flush=True)

    # Reproduction check vs consec3 validation (arm A, all seeds)
    ref = json.loads((ROOT / "data/consec3_prereg_validation_2026-12-28.json")
                     .read_text())
    ref_by = {t["seed"]: t for t in ref["trials"]}
    rows_a = evaluate(trials, SEEDS, "A", None, None, None)
    repro = {}
    for r in rows_a:
        want = ref_by[r["seed"]]["rules"]["consec3"]
        repro[r["seed"]] = bool(
            r["healthy_frac_alpha_lt_0p15"] == want["healthy_frac_alpha_lt_0p15"]
            and r["healthy_alpha_deficit_s"] == want["healthy_alpha_deficit_s"]
            and r["fall_lead_ms"] == want["fall_lead_ms"])
    print("reproduction arm A vs consec3 validation:", repro)
    assert all(repro.values()), "arm A does not reproduce; pilot invalid"

    halves = [([s for s in SEEDS if s % 2 == 0], [s for s in SEEDS if s % 2 == 1]),
              ([s for s in SEEDS if s % 2 == 1], [s for s in SEEDS if s % 2 == 0])]
    result = {"test": "conditional-normalisation pilot, consumed seeds 600-611, cross-fit",
              "date": "2026-12-29", "diagnostic_only": True,
              "note": "post-hoc pilot on consumed seeds; not a validation; "
                      "no fresh seeds, no runtime change, no training; "
                      "final 400-419 / v6 reserve 500-511 untouched",
              "reproduction_armA_exact": repro, "arms": {}}
    for arm in ("A", "B", "C"):
        for cap in ([None] if arm == "A" else [None, 1.0]):
            name = arm if cap is None else f"{arm}_cap1.0"
            rows, cal_info = [], []
            if arm == "A":
                rows = rows_a
            else:
                for cal, ev in halves:
                    stats, z_thr, splits = calibrate(trials, cal, arm)
                    cal_info.append({
                        "cal_seeds": cal, "z_thr": round(z_thr, 3),
                        "bins": {str(k): {"mu": round(v[0], 4),
                                          "sigma": round(v[1], 4),
                                          "equiv_err_thr": round(v[0] + z_thr * v[1], 4)}
                                 for k, v in sorted(stats.items())},
                        "tilt_splits": {str(k): round(v, 4)
                                        for k, v in sorted(splits.items())}})
                    rows.extend(evaluate(trials, ev, arm, stats, z_thr, splits, cap))
                rows.sort(key=lambda r: r["seed"])
            result["arms"][name] = {"summary": summarise(rows), "rows": rows,
                                    "calibration": cal_info}
            print(name, json.dumps(result["arms"][name]["summary"]), flush=True)
            print(name, "cal", json.dumps(cal_info), flush=True)
            print(name, "rows", json.dumps(rows), flush=True)
    # Arm D (sensitivity, declared after seeing B/C calibration
    # contamination, before running D): mu/sigma per vx_sign calibrated
    # only on clean surviving seeds 608/610 (known-good calibration
    # analogue), evaluated on all 600-611; 608/610 are in-sample for D,
    # so read D on 607 + fall leads, not on 608/610. Upper-bound shape
    # test only: if D also fails, combo shape is dead; if D works, combo
    # viability hinges on a clean calibration protocol, which must be
    # pre-registered separately from fresh evaluation seeds.
    stats_d, z_d, splits_d = calibrate(trials, [608, 610], "B")
    rows_d = evaluate(trials, SEEDS, "B", stats_d, z_d, splits_d)
    result["arms"]["D_clean_cal_608_610"] = {
        "summary": summarise(rows_d), "rows": rows_d,
        "calibration": [{"cal_seeds": [608, 610], "z_thr": round(z_d, 3),
                         "bins": {str(k): {"mu": round(v[0], 4),
                                           "sigma": round(v[1], 4),
                                           "equiv_err_thr": round(v[0] + z_d * v[1], 4)}
                                  for k, v in sorted(stats_d.items())}}]}
    print("D_clean_cal_608_610", json.dumps(result["arms"]["D_clean_cal_608_610"]["summary"]), flush=True)
    print("D cal", json.dumps(result["arms"]["D_clean_cal_608_610"]["calibration"]), flush=True)
    print("D rows", json.dumps(rows_d), flush=True)
    np.savez(ROOT / "data/condnorm_pilot_trials_2026-12-29.npz",
             **{f"errs_{s}": trials[s]["errs"] for s in SEEDS},
             **{f"vx_{s}": trials[s]["vx_sign"] for s in SEEDS},
             **{f"tilt_{s}": trials[s]["tilt"] for s in SEEDS},
             **{f"fallen_{s}": trials[s]["fallen"] for s in SEEDS})
    result["wall_s"] = round(time.time() - t0, 1)
    out = ROOT / "data/condnorm_pilot_consumed_2026-12-29.json"
    out.write_text(json.dumps(result, indent=2))
    print("wrote", out, "wall", result["wall_s"])


if __name__ == "__main__":
    main()
