"""consec3 pre-registered validation on fresh seeds 600-611.

Criteria locked before running in
~/workspace/proactivity/consec3-prereg-2026-12-28.md. Same target-switch
trajectory as integration part 2, zero-residual spinal + 5.7M forward
shadow, alpha simulated offline (no feedback). No training, no runtime
change, final seeds 400-419 and v6 selection reserve 500-511 untouched.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/consec3_prereg_validation.py
"""
from __future__ import annotations
import itertools, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from alpha_motion_persistence_probe import run_trial_errs, simulate_alpha, THR, CAP
from integration_test_target_switch import DT, SEGMENTS

SEEDS = list(range(600, 612))

def decay_mask(errs, rule):
    bad = np.isfinite(errs) & (errs > THR)
    if rule == "current":
        return bad
    if rule.startswith("consec"):
        n = int(rule[6])
        m = np.zeros_like(bad); run = 0
        for i, b in enumerate(bad):
            run = run + 1 if b else 0
            m[i] = run >= n
        if rule.endswith("+bypass"):
            m |= np.isfinite(errs) & (errs > 1.0)
        return m
    raise ValueError(rule)

def healthy_motion_idx(n_ticks, fallen):
    idx = []
    for t0, t1, vx in SEGMENTS:
        if vx == 0.0: continue
        lo, hi = int(t0/DT), min(int(t1/DT), n_ticks)
        if fallen:
            hi = min(hi, n_ticks - int(1.0/DT))
        idx.extend(range(lo, max(lo, hi)))
    return np.asarray(idx, dtype=int)

def main():
    t0 = time.time(); trials = []
    rules = ("current", "consec2", "consec3", "consec4", "consec3+bypass")
    for seed in SEEDS:
        errs, fallen = run_trial_errs(seed, obs_only=False)
        n = len(errs); hidx = healthy_motion_idx(n, fallen)
        bad = np.isfinite(errs) & (errs > THR)
        hbad = bad[hidx] if len(hidx) else np.array([], bool)
        runs = [len(list(g)) for k, g in itertools.groupby(hbad) if k]
        rec = {"seed": seed, "fallen": bool(fallen), "ticks": n,
               "healthy_motion_ticks": int(len(hidx)),
               "healthy_bad_frac": round(float(hbad.mean()),4) if len(hbad) else None,
               "healthy_max_bad_run": max(runs) if runs else 0,
               "healthy_runs_ge3_per_min": round(
                   sum(r>=3 for r in runs) / (len(hidx)*DT/60),3) if len(hidx) else None,
               "rules": {}}
        for rule in rules:
            traj = simulate_alpha(decay_mask(errs, rule))
            a = traj[hidx] if len(hidx) else np.array([])
            below = np.flatnonzero(traj < 0.15)
            # recovery: after last motion segment end (8s) or fall, time to >=0.28
            start = min(int(8.0/DT), n-1)
            recov = None
            for i in range(start, n):
                if traj[i] >= 0.28:
                    recov = round((i-start)*DT,3); break
            rec["rules"][rule] = {
                "healthy_alpha_min": round(float(a.min()),4) if len(a) else None,
                "healthy_frac_alpha_lt_0p15": round(float((a<0.15).mean()),4) if len(a) else None,
                "healthy_alpha_deficit_s": round(float(np.maximum(CAP-a,0).sum()*DT),4) if len(a) else None,
                "first_tick_alpha_lt_0p15": int(below[0]) if len(below) else None,
                "fall_lead_ms": round((n-1-below[0])*DT*1000,1) if fallen and len(below) else None,
                "recovery_s_after_8s": recov}
        trials.append(rec)
        print(seed, "fallen", fallen, "consec3",
              rec["rules"]["consec3"], flush=True)
    def worst(rule, key): return max(t["rules"][rule][key] for t in trials if t["rules"][rule][key] is not None)
    def pooled(rule):
        num = sum((t["rules"][rule]["healthy_frac_alpha_lt_0p15"] or 0)*t["healthy_motion_ticks"] for t in trials)
        return num / sum(t["healthy_motion_ticks"] for t in trials)
    falls = [t for t in trials if t["fallen"]]
    crit = {
        "1_worst_seed_frac_lt_0p15_le_1pct": {"value": worst("consec3","healthy_frac_alpha_lt_0p15"),
            "pass": worst("consec3","healthy_frac_alpha_lt_0p15") <= 0.01},
        "2_worst_seed_deficit_le_0p05s": {"value": worst("consec3","healthy_alpha_deficit_s"),
            "pass": worst("consec3","healthy_alpha_deficit_s") <= 0.05},
        "3_fall_lead_ge_20ms": {"falls": len(falls),
            "leads_ms": [t["rules"]["consec3"]["fall_lead_ms"] for t in falls],
            "pass": (all((t["rules"]["consec3"]["fall_lead_ms"] or -1) >= 20 for t in falls)
                     if falls else None)},
        "4_sensitivity_pooled_le_5pct": {"consec2": round(pooled("consec2"),4),
            "consec4": round(pooled("consec4"),4),
            "pass": pooled("consec2") <= 0.05 and pooled("consec4") <= 0.05}}
    verdict = all(c["pass"] for c in crit.values() if c["pass"] is not None)
    result = {"test": "consec3 pre-registered validation, fresh seeds 600-611",
        "date": "2026-12-28", "prereg": "~/workspace/proactivity/consec3-prereg-2026-12-28.md",
        "note": "offline alpha on shadow err series, no feedback; no training; "
                "runtime unchanged; final 400-419 / v6 reserve 500-511 untouched; "
                "seeds 600-611 now consumed",
        "criteria": crit, "verdict_pass": bool(verdict),
        "pooled_frac_lt_0p15": {r: round(pooled(r),4) for r in rules},
        "trials": trials, "wall_s": round(time.time()-t0,1)}
    out = ROOT/"data/consec3_prereg_validation_2026-12-28.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"criteria": crit, "verdict_pass": verdict,
                      "pooled": result["pooled_frac_lt_0p15"],
                      "wall_s": result["wall_s"]}, indent=2))

if __name__ == "__main__":
    main()
