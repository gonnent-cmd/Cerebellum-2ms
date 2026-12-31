"""int8 quantisation noise on REAL trajectories (2026-12-29).

2026-12-26 latency probe rejected naive dynamic int8 because forward
RMSE diff vs fp32 was 0.130 on RANDOM (out-of-distribution) inputs,
larger than the standing prediction-error median ~0.07 -- but flagged
the caveat: retest on real recorded trajectories before deciding.
This probe does that retest.

Method: capture obs/baseline sequences from consumed seeds only
(stand 340; target-switch 342 survive, 607 survive w/ healthy long
bad-runs, 608 clean survive, 601 fallen), zero-residual spinal
baseline issued throughout (shadow, alpha=0), then replay each
sequence through fp32 / int8-all-Linear / int8-with-forward-head-fp32
with identical normalisation and prediction-error computation as
robot_control/inference.py. Validation: fp32 err series must match
known aggregates (alpha probe segment stats for 342; consec3 healthy
bad frac / max run for 601/607/608).

No training, no runtime change, final seeds 400-419 and v6 reserve
500-511 untouched; all seeds here already consumed.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/int8_real_trajectory_probe.py
"""
from __future__ import annotations
import copy, itertools, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from integration_test_shadow import NEUTRAL, CKPT
from integration_test_target_switch import DT, SEGMENTS, BASE_PHASE_RATE, RAMP_S, segment_vx

THR = 0.5


def capture(seed, mode):
    """mode: 'stand' (10 s, vx=0) or 'switch' (target-switch trajectory).
    Returns obs (T,89), baseline (T,27), fallen. Spinal baseline issued."""
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance
    max_ticks = int(10.0 / DT)
    sim = G1Sim(seed=seed, max_steps=max_ticks)
    balance = SpinalBalance()
    sim.target_vx = 0.0
    obs = sim.reset()
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    cpg_scale, com_home_x, phase_action = 0.0, 0.033, -BASE_PHASE_RATE
    obss, bases, fallen = [], [], False
    for t in range(max_ticks):
        vx = segment_vx(t * DT) if mode == "switch" else 0.0
        sim.target_vx = vx
        k = min(1.0, DT / RAMP_S)
        cpg_scale += k * ((min(1.0, abs(vx) / 0.3) if vx else 0.0) - cpg_scale)
        com_home_x += k * ((0.033 + 0.1 * vx) - com_home_x)
        phase_action += k * ((np.sign(vx) * BASE_PHASE_RATE
                              - BASE_PHASE_RATE) - phase_action)
        balance.com_home = np.array([com_home_x, 0.0])
        baseline = NEUTRAL.copy()
        if mode == "switch":
            baseline[24] = np.clip(phase_action, -0.05, 0.05)
        obss.append(obs.copy()); bases.append(baseline.copy())
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        offsets = balance.offsets(com, (com - prev_com) / DT)
        prev_com = com
        obs, _r, done, info = sim.step(
            baseline, extra_q_offset=offsets,
            cpg_scale=cpg_scale if mode == "switch" else 0.0)
        if info["fallen"]:
            fallen = True; break
        if done:
            break
    return np.asarray(obss), np.asarray(bases), fallen


def load_variants():
    import torch
    from robot_control.data import Normalizer
    from robot_control.model import CerebellarControlModel
    torch.set_num_threads(1)
    ckpt = torch.load(ROOT / CKPT, map_location="cpu", weights_only=False)
    base = CerebellarControlModel(ckpt["config"])
    base.load_state_dict(ckpt["state_dict"]); base.eval()
    q_all = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    q_all.eval()
    q_hybrid = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    q_hybrid.forward_head = copy.deepcopy(base.forward_head)
    q_hybrid.eval()
    n = ckpt["normalizer"]
    norm_obs = Normalizer(np.asarray(n["obs_mean"]), np.asarray(n["obs_std"]))
    norm_next = Normalizer(np.asarray(n["next_mean"]), np.asarray(n["next_std"]))
    return {"fp32": base, "int8_all": q_all,
            "int8_fwd_fp32": q_hybrid}, norm_obs, norm_next


def replay(model, obss, bases, norm_obs, norm_next):
    """Mirror inference.py: err = RMSE(prev fwd pred, normalised obs
    forward-fields); fwd conditioned on issued (= baseline, alpha 0)."""
    import torch
    from robot_control.inference import OBS_TO_FORWARD_IDX, _obs_in_range
    from robot_control.model import bound_inverse_action
    errs = np.full(len(obss), np.nan)
    invs, fwds, lat = [], [], []
    hidden, prev_pred, last_err = None, None, np.nan
    with torch.inference_mode():
        for t in range(len(obss)):
            # Mirror inference.py invalid-tick path: out-of-range/NaN obs
            # skips the model tick entirely (hidden unchanged), clears
            # the stored prediction, reports NaN error that tick; the
            # next valid tick reports the stale last error (no prev pred).
            if not np.all(np.isfinite(obss[t])) or not _obs_in_range(obss[t]):
                prev_pred = None
                invs.append(np.full(27, np.nan)); fwds.append(np.full(39, np.nan))
                lat.append(np.nan)
                continue
            if prev_pred is not None:
                cur = norm_next(obss[t][OBS_TO_FORWARD_IDX].astype(np.float32))
                last_err = float(np.sqrt(np.mean((prev_pred - cur) ** 2)))
            errs[t] = last_err
            x = np.clip(norm_obs(obss[t].astype(np.float32)), -10.0, 10.0)
            xt = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)
            issued = torch.from_numpy(bases[t]).unsqueeze(0).unsqueeze(0)
            t0 = time.perf_counter()
            state, hidden = model.trunk_state(xt, hidden)
            inv = bound_inverse_action(model.inverse_head(state))
            fwd = model.predict_forward(state, issued)
            lat.append((time.perf_counter() - t0) * 1000.0)
            invs.append(inv.numpy()[0, 0]); fwds.append(fwd.numpy()[0, 0])
            prev_pred = fwds[-1]
    return errs, np.asarray(invs), np.asarray(fwds), np.asarray(lat)


def healthy_motion_idx(n_ticks, fallen):
    idx = []
    for t0, t1, vx in SEGMENTS:
        if vx == 0.0:
            continue
        lo, hi = int(t0 / DT), min(int(t1 / DT), n_ticks)
        if fallen:
            hi = min(hi, n_ticks - int(1.0 / DT))
        idx.extend(range(lo, max(lo, hi)))
    return np.asarray(idx, dtype=int)


def seg_stats(errs):
    out = {}
    for t0, t1, vx in SEGMENTS:
        e = errs[int(t0 / DT):int(t1 / DT)]
        e = e[np.isfinite(e)]
        out[f"{vx:+.2f}@{t0:.0f}s"] = {
            "n": int(len(e)),
            "pred_err_median": round(float(np.median(e)), 4) if len(e) else None,
            "pred_err_over_0p5_frac": round(float(np.mean(e > THR)), 4) if len(e) else None}
    return out


def main():
    t_start = time.time()
    variants, norm_obs, norm_next = load_variants()
    plan = [(340, "stand"), (342, "stand"), (342, "switch"), (601, "switch"),
            (607, "switch"), (608, "switch")]
    # validation references
    alpha_ref = json.loads((ROOT / "data/alpha_motion_persistence_probe_2026-12-27.json").read_text())
    ref342 = next(t for t in alpha_ref["trials"]
                  if t["seed"] == 342 and not t["obs_only_control"])
    shadow_ref = json.loads((ROOT / "data/integration_test_shadow_2026-12-26.json").read_text())
    shadow_stand = {t["seed"]: t for t in shadow_ref["trials"] if t["name"] == "stand_10s"}
    consec_ref = json.loads((ROOT / "data/consec3_prereg_validation_2026-12-28.json").read_text())
    ref_by_seed = {t["seed"]: t for t in consec_ref["trials"]}

    trials, validation = [], []
    for seed, mode in plan:
        obss, bases, fallen = capture(seed, mode)
        res = {name: replay(m, obss, bases, norm_obs, norm_next)
               for name, m in variants.items()}
        e32, inv32, fwd32, _ = res["fp32"]
        # --- validation of fp32 replay against prior reports ---
        if mode == "stand" and seed in shadow_stand:
            want = shadow_stand[seed]
            e = e32[np.isfinite(e32)]
            ok = (len(e32) == want["ticks_alive"] and fallen == want["fallen"]
                  and round(float(np.median(e)), 4) == want["pred_err_median"]
                  and round(float(np.mean(e > THR)), 4) == want["pred_err_over_0p5_frac"])
            validation.append({"seed": seed, "check": "stand aggregates vs integration part 1",
                               "match": bool(ok), "fallen": bool(fallen)})
        if seed == 342 and mode == "switch":
            got, want = seg_stats(e32), ref342["segments"]
            ok = all(got[k]["n"] == want[k]["n"] and
                     (want[k]["n"] == 0 or
                      (got[k]["pred_err_median"] == want[k]["pred_err_median"] and
                       got[k]["pred_err_over_0p5_frac"] == want[k]["pred_err_over_0p5_frac"]))
                     for k in want)
            validation.append({"seed": seed, "check": "segment stats vs alpha probe",
                               "match": bool(ok), "fallen": bool(fallen)})
        if seed in ref_by_seed:
            hidx = healthy_motion_idx(len(e32), fallen)
            hbad = (np.isfinite(e32) & (e32 > THR))[hidx]
            runs = [len(list(g)) for k, g in itertools.groupby(hbad) if k]
            want = ref_by_seed[seed]
            ok = (round(float(hbad.mean()), 4) == want["healthy_bad_frac"]
                  and (max(runs) if runs else 0) == want["healthy_max_bad_run"]
                  and fallen == want["fallen"] and len(e32) == want["ticks"])
            validation.append({"seed": seed, "check": "healthy bad frac/max run vs consec3",
                               "match": bool(ok), "fallen": bool(fallen)})
        rec = {"seed": seed, "mode": mode, "fallen": bool(fallen),
               "ticks": int(len(obss)), "variants": {}}
        for name, (errs, inv, fwd, lat) in res.items():
            e = errs[np.isfinite(errs)]
            entry = {
                "err_median": round(float(np.median(e)), 4),
                "err_p95": round(float(np.percentile(e, 95)), 4),
                "err_over_0p5_frac": round(float(np.mean(e > THR)), 4),
                "latency_ms_median": round(float(np.nanmedian(lat[200:])), 3),
                "latency_ms_p95": round(float(np.nanpercentile(lat[200:], 95)), 3)}
            if name != "fp32":
                both = np.isfinite(errs) & np.isfinite(e32)
                d_err = np.abs(errs[both] - e32[both])
                d_fwd = fwd - fwd32
                d_inv = np.abs(inv - inv32)
                entry.update({
                    "err_abs_diff_vs_fp32_median": round(float(np.median(d_err)), 4),
                    "err_abs_diff_vs_fp32_p95": round(float(np.percentile(d_err, 95)), 4),
                    "err_abs_diff_vs_fp32_max": round(float(d_err.max()), 4),
                    "fwd_rmse_diff_vs_fp32": round(float(np.sqrt(np.nanmean(d_fwd ** 2))), 4),
                    "fwd_rmse_diff_first500": round(float(np.sqrt(np.nanmean(d_fwd[:500] ** 2))), 4),
                    "fwd_rmse_diff_last500": round(float(np.sqrt(np.nanmean(d_fwd[-500:] ** 2))), 4),
                    "inv_max_abs_diff_vs_fp32": round(float(np.nanmax(d_inv)), 4),
                    "bad_tick_flip_frac_vs_fp32": round(
                        float(np.mean((errs[both] > THR) != (e32[both] > THR))), 4)})
            rec["variants"][name] = entry
        trials.append(rec)
        print(seed, mode, "fallen", fallen,
              {k: (v["err_median"], v["err_over_0p5_frac"],
                   v.get("fwd_rmse_diff_vs_fp32")) for k, v in rec["variants"].items()},
              flush=True)

    result = {
        "test": "int8 quantisation noise on real trajectories, diagnostic only",
        "date": "2026-12-29",
        "note": "consumed seeds only (340 stand; 342/601/607/608 target-switch); "
                "shadow alpha=0, spinal baseline issued; no training, runtime "
                "unchanged; final 400-419 / v6 reserve 500-511 untouched. "
                "Random-input comparison from 2026-12-26: fwd RMSE diff 0.130 "
                "(int8 all) / 0.126 (fwd fp32), inv max diff 0.0056.",
        "validation": validation,
        "trials": trials,
        "wall_s": round(time.time() - t_start, 1)}
    out = ROOT / "data/int8_real_trajectory_probe_2026-12-29.json"
    out.write_text(json.dumps(result, indent=2))
    print("validation", validation)
    print("wall_s", result["wall_s"], "->", out)


if __name__ == "__main__":
    main()
