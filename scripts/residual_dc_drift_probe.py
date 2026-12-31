"""Diagnostic probe (2026-12-26): is the v5 residual DC / CUSUM the
SOURCE of the late guard drift, or a compensation for it?

Question (Muse78 suggestion, 2026-12-26): monitor the residual's
quasi-constant (DC) component / cumulative sum (CUSUM) to identify
the drift source early. Prior evidence: subtracting a slow EMA of
the residual (high-pass tau 0.5/1.5 s, residual_adapt_probe.py)
made 7 s guard falls WORSE (raw 13/40 -> hp0.5 17/40, hp1.5 16/40),
which already hints the DC part may be load-bearing compensation
rather than the fault. This probe tests discriminability directly:
does early residual DC distinguish the scenarios that later become
bad flips?

Design (predeclared before running; no metric added after seeing
results, no training, no criterion change):
- Scenarios: GUARD x consumed selection seeds 340-347 (40), 7 s,
  paired zero vs v5 raw, alpha=0.3, theta from
  data/residual_es_v5.state.npz. Final seeds 400-419 untouched.
- Per tick recorded: residual 8-d (applied; for the zero variant
  also the shadow v5 residual theta would have issued along the
  zero trajectory, computed but NOT actuated), roll/pitch
  obs[36:38], CoM xy, foot obs[48:56] (Fz L/R, contact L/R,
  foot-frame CoP x/y L/R). Row t: residual computed from obs_t,
  tilt/CoM/foot are the post-step state. Window statistics use
  alive ticks only, excluding the fall tick itself.
- Windows (s): 0-0.5 (pre-push; push is 1.0-1.2 s), 0.5-1.5
  (contains push, ends before every bad-flip fall), 1.5-3.5,
  3.5-7.0. Late windows are truncated by falls (survivorship
  bias): descriptive only, never used for discrimination claims.
- Groups (union of the 1750/3500-tick horizons of the adapt
  probe, matching its bad-flip lists): bad_flip = raw falls by
  1750 or by 3500 while zero does not fall by the same horizon
  (stand/341@1181, -x50/346@1747, -y50/343@3002; note zero
  stand/341 eventually falls at 2517, so strict-3500 bad flips
  are only 2 -- reported as sensitivity); good_flip = mirror
  image (n=5 union, 4 strict-3500); both_survive = both alive
  at 3500 (n=23); other = the rest, excluded from the 3-class
  contrast but kept in across-scenario correlations.
- Predeclared metrics, per scenario/variant/window: residual
  mean vector (8-d), ||mean||, per-dim sign consistency
  |mean_d|/mean|r_d|, aggregate consistency
  ||mean||/mean_tick||r||, mean tick ||r||; CUSUM (plain
  cumulative sum, allowance k=0) vector/norm at 0.5/1.5/3.5/7 s
  and peak ||CUSUM|| over alive ticks -- note CUSUM norm at a
  fixed full window is exactly window length x ||mean||, so it
  is NOT independent evidence beyond DC strength; tilt window
  means, linear slopes (rad/s), max |tilt|; CoM means/slopes;
  foot means and Fz asymmetry; subsequent drift = window-mean
  change (1.5-3.5 minus 0.5-1.5 primary; 3.5-7 minus 0.5-1.5
  and minus 1.5-3.5 secondary, null if a window has <50 alive
  ticks); cosine between early (0.5-1.5) and later residual
  mean vectors within a scenario.
- Predeclared discrimination tests (early windows 0-0.5 and
  0.5-1.5 only, raw variant): rank of each bad flip among all
  40 for DC norm / aggregate consistency / mean ||r|| /
  CUSUM norm at 1.5 s; Mann-Whitney AUC (higher = more
  bad-like) bad vs both_survive and bad vs good_flip
  (descriptive only, n_bad=3: AUC>=0.8 strong, 0.65-0.8 weak,
  ~0.5 none, <=0.35 reversed); pairwise cosine of early mean
  vectors within bad flips and bad vs other-group centroids
  (>0.5 consistent direction, 0-0.5 weak, <0 inconsistent);
  same early DC metrics for the zero-trajectory shadow
  residual under the same group labels, plus paired
  raw-minus-shadow DC norm.
- Alignment: the residual lives in synergy-8 space; there is
  NO direct roll/pitch projection and none is invented. Instead
  predeclared per-dim Pearson correlations across the 40 raw
  scenarios (sensitivity: 31 contrast-group scenarios) between
  early mean residual dim d (0.5-1.5 primary, 0-0.5 secondary)
  and subsequent tilt drift (dRoll, dPitch) and CoM drift
  (dComX, dComY), 1.5-3.5 minus 0.5-1.5. 8x4=32 correlations:
  |r|>=0.5 is only "notable", the max of 32 must be read with
  multiplicity in mind; a source story needs consistent dims,
  not one cherry-picked r.
- Interpretation rule (predeclared): DC-as-source is supported
  only if bad flips separate early (AUC clearly >0.5 vs BOTH
  contrast groups), their early DC directions are mutually
  consistent, and early DC aligns with subsequent tilt drift;
  if DC does not separate bad flips (or good flips / survivors
  carry equal or stronger DC), directions are inconsistent, or
  alignment is weak/mixed -- combined with high-pass removal
  making falls worse -- the conclusion is DC behaves more like
  compensation than source, and a DC/CUSUM watchdog or mean
  penalty is not justified for v6 on this evidence. n_bad=3
  caps every claim at diagnostic, never promotion-grade.
- Faithfulness gate: zero/raw falls and bad/good flips at
  1750/3500 ticks and every per-scenario ticks_alive must match
  data/residual_v5_adapt_probe.json exactly. On mismatch the
  script writes only the faithfulness failure and exits 2
  without computing/interpretating any DC metric.

Outputs: data/residual_v5_dc_drift_probe.json (metrics) and
data/residual_v5_dc_drift_traces.npz (per-tick traces, float32).

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/residual_dc_drift_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from residual_es import (ALPHA, DIRECTIONS, DT, GUARD, PUSH_DURATION_S,
                         Evaluator, norm_scenario)

VARIANTS = ["zero", "raw"]
WINDOWS = [(0.0, 0.5), (0.5, 1.5), (1.5, 3.5), (3.5, 7.0)]
WIN_NAMES = ["0-0.5", "0.5-1.5", "1.5-3.5", "3.5-7"]
MAX_TICKS = 3500


def run(ev, theta, scenarios, batch=32):
    """Adapt-probe rollout structure, zero/raw only, per-tick traces.

    Applied residual is exactly the adapt probe's (zero variant
    applies 0); the shadow residual (theta along either trajectory)
    is recorded for both variants but never actuated for zero."""
    import torch
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance

    jobs = [(vi, si) for vi in range(len(VARIANTS))
            for si in range(len(scenarios))]
    traces = {}
    obs_mean, obs_std = ev.norm["obs_mean"], ev.norm["obs_std"]
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        B = len(chunk)
        sims, balances, obs_list = [], [], []
        for vi, si in chunk:
            sc = norm_scenario(scenarios[si])
            sim = G1Sim(seed=sc["seed"], max_steps=MAX_TICKS)
            sim.target_vx = 0.0
            sims.append(sim)
            balances.append(SpinalBalance())
            obs_list.append(sim.reset())
        theta_t = torch.from_numpy(np.stack(
            [theta] * B).astype(np.float32))
        prev_com = [s.data.subtree_com[s._pelvis_id][:2].copy()
                    for s in sims]
        alive = np.ones(B, dtype=bool)
        fallen = np.zeros(B, dtype=bool)
        ticks_alive = np.full(B, MAX_TICKS)
        tilt_max = np.zeros(B)
        rec = [{"resid_shadow": [], "tilt": [], "com": [], "foot": []}
               for _ in range(B)]
        hidden = None
        with torch.no_grad():
            for t in range(MAX_TICKS):
                if not alive.any():
                    break
                obs_arr = np.stack(obs_list)
                x = np.clip((obs_arr - obs_mean) / obs_std, -10, 10)
                xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(1)
                state, hidden = ev.model.trunk_state(xt, hidden)
                s = state[:, 0, :]
                aug = torch.cat([s, torch.ones(B, 1)], dim=1)
                raw = torch.einsum("bij,bj->bi", theta_t, aug)
                shadow = (ALPHA * (torch.sigmoid(raw) - 0.5)).numpy()
                ts = t * DT
                for b in range(B):
                    if not alive[b]:
                        continue
                    vi, si = chunk[b]
                    r_shadow = shadow[b].astype(np.float64)
                    r = r_shadow if VARIANTS[vi] == "raw" \
                        else np.zeros(8)
                    sc = norm_scenario(scenarios[si])
                    dx, dy = DIRECTIONS[sc["direction"]]
                    sim = sims[b]
                    if sc["push_start_s"] <= ts < sc["push_start_s"] + \
                            PUSH_DURATION_S:
                        sim.data.xfrc_applied[sim._pelvis_id, 0:3] = \
                            [sc["force_n"] * dx, sc["force_n"] * dy, 0.0]
                    else:
                        sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
                    com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
                    com_vel = (com - prev_com[b]) / DT
                    prev_com[b] = com
                    offsets = balances[b].offsets(com, com_vel)
                    act = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8
                                   + [0.0] * 3, dtype=np.float32)
                    act[0:8] = 0.5 + r
                    obs, _r, done, info = sim.step(
                        act, extra_q_offset=offsets, cpg_scale=0.0)
                    obs_list[b] = obs
                    rec[b]["resid_shadow"].append(
                        r_shadow.astype(np.float32))
                    rec[b]["tilt"].append(obs[36:38].astype(np.float32))
                    rec[b]["com"].append(
                        sim.data.subtree_com[sim._pelvis_id][:2]
                        .astype(np.float32))
                    rec[b]["foot"].append(obs[48:56].astype(np.float32))
                    tilt_max[b] = max(tilt_max[b], abs(float(obs[36])),
                                      abs(float(obs[37])))
                    if info["fallen"]:
                        fallen[b] = True
                        alive[b] = False
                        ticks_alive[b] = t + 1
                    elif done:
                        alive[b] = False
        for b, (vi, si) in enumerate(chunk):
            traces[(VARIANTS[vi], si)] = {
                "scenario": list(scenarios[si]),
                "fallen": bool(fallen[b]),
                "ticks_alive": int(ticks_alive[b]),
                "max_tilt_rad": round(float(tilt_max[b]), 4),
                **{k: np.stack(v) if v else
                   np.zeros((0, {"resid_shadow": 8, "tilt": 2,
                                 "com": 2, "foot": 8}[k]),
                            dtype=np.float32)
                   for k, v in rec[b].items()}}
        print(f"chunk {start}-{start + B - 1} done", flush=True)
    return traces


def summarise_outcomes(traces, scenarios):
    out = {}
    for name in VARIANTS:
        rows = [traces[(name, si)] for si in range(len(scenarios))]
        zero = [traces[("zero", si)] for si in range(len(scenarios))]
        entry = {}
        for h in (1750, 3500):
            fell = [r["fallen"] and r["ticks_alive"] <= h for r in rows]
            zfell = [r["fallen"] and r["ticks_alive"] <= h for r in zero]
            entry[f"falls_by_{h}"] = int(sum(fell))
            entry[f"bad_flips_by_{h}"] = sorted(
                rows[i]["scenario"] + [rows[i]["ticks_alive"]]
                for i in range(len(rows)) if fell[i] and not zfell[i])
            entry[f"good_flips_by_{h}"] = sorted(
                rows[i]["scenario"] + [rows[i]["ticks_alive"]]
                for i in range(len(rows)) if zfell[i] and not fell[i])
        out[name] = entry
    return out


def faithfulness(traces, scenarios, outcomes):
    ref = json.loads((ROOT / "data/residual_v5_adapt_probe.json")
                     .read_text())
    problems = []
    for name in VARIANTS:
        for h in (1750, 3500):
            if outcomes[name][f"falls_by_{h}"] != \
                    ref["guard"][name][f"falls_by_{h}"]:
                problems.append(
                    f"{name} falls_by_{h}: got "
                    f"{outcomes[name][f'falls_by_{h}']}, ref "
                    f"{ref['guard'][name][f'falls_by_{h}']}")
            for kind in ("bad", "good"):
                got = {tuple(x) for x in
                       outcomes[name][f"{kind}_flips_by_{h}"]}
                exp_list = ref["guard"][name].get(
                    f"{kind}_flips_by_{h}")
                if isinstance(exp_list, int):
                    if len(got) != exp_list:
                        problems.append(
                            f"{name} {kind}_flips_by_{h} count: got "
                            f"{len(got)}, ref {exp_list}")
                elif got != {tuple(x) for x in exp_list}:
                    problems.append(
                        f"{name} {kind}_flips_by_{h}: got {sorted(got)},"
                        f" ref {sorted(map(tuple, exp_list))}")
        for si in range(len(scenarios)):
            r = ref["guard_rows"][f"{name}|{si}"]
            got = traces[(name, si)]
            if got["ticks_alive"] != r["ticks_alive"] or \
                    got["fallen"] != r["fallen"] or \
                    list(got["scenario"]) != list(r["scenario"]):
                problems.append(
                    f"{name}|{si} {got['scenario']}: got fallen="
                    f"{got['fallen']} ticks={got['ticks_alive']}, ref "
                    f"fallen={r['fallen']} ticks={r['ticks_alive']}")
    return {"passed": not problems, "problems": problems,
            "reference": "data/residual_v5_adapt_probe.json"}


def alive_rows(tr):
    """Rows strictly before the fall tick (all rows if survived)."""
    n = tr["ticks_alive"] - 1 if tr["fallen"] else tr["ticks_alive"]
    return max(n, 0)


def slope(t_s, y):
    if len(y) < 10:
        return None
    return float(np.polyfit(t_s, y, 1)[0])


def window_metrics(tr, resid):
    """resid: (T,8) residual series to analyse (applied for raw,
    shadow for zero). Tilt/CoM/foot from the same trajectory."""
    n_alive = alive_rows(tr)
    out = {}
    for (w0, w1), wname in zip(WINDOWS, WIN_NAMES):
        a, b = int(round(w0 / DT)), min(int(round(w1 / DT)), n_alive)
        if b - a < 1:
            out[wname] = {"n_ticks": 0}
            continue
        r = resid[a:b].astype(np.float64)
        tilt = tr["tilt"][a:b].astype(np.float64)
        com = tr["com"][a:b].astype(np.float64)
        foot = tr["foot"][a:b].astype(np.float64)
        t_s = np.arange(a, b) * DT
        mean_vec = r.mean(axis=0)
        mean_abs = np.abs(r).mean(axis=0)
        mean_norm = float(np.linalg.norm(r, axis=1).mean())
        out[wname] = {
            "n_ticks": int(b - a),
            "resid_mean": mean_vec.tolist(),
            "resid_mean_norm": float(np.linalg.norm(mean_vec)),
            "resid_mean_abs_per_dim": mean_abs.tolist(),
            "sign_consistency_per_dim": (
                np.abs(mean_vec) / np.maximum(mean_abs, 1e-12)).tolist(),
            "sign_consistency_agg": float(
                np.linalg.norm(mean_vec) / max(mean_norm, 1e-12)),
            "mean_resid_norm": mean_norm,
            "tilt_mean": tilt.mean(axis=0).tolist(),
            "tilt_slope_rad_s": [slope(t_s, tilt[:, 0]),
                                 slope(t_s, tilt[:, 1])],
            "tilt_max_abs": float(np.abs(tilt).max()),
            "com_mean": com.mean(axis=0).tolist(),
            "com_slope_m_s": [slope(t_s, com[:, 0]),
                              slope(t_s, com[:, 1])],
            "foot_mean": foot.mean(axis=0).tolist(),
            "fz_asym_mean": float((foot[:, 0] - foot[:, 1]).mean()),
        }
    # CUSUM (k=0) over alive rows.
    r_alive = resid[:n_alive].astype(np.float64)
    cusum = np.cumsum(r_alive, axis=0) if n_alive else \
        np.zeros((0, 8))
    cusum_norms = np.linalg.norm(cusum, axis=1) if n_alive else \
        np.zeros(0)
    cus = {}
    for label, tick in [("0.5s", 250), ("1.5s", 750),
                        ("3.5s", 1750), ("7s", 3500)]:
        k = min(tick, n_alive)
        cus[label] = {
            "n_ticks": int(k),
            "vector": cusum[k - 1].tolist() if k else None,
            "norm": float(cusum_norms[k - 1]) if k else None}
    cus["peak_norm_alive"] = float(cusum_norms.max()) if n_alive \
        else None
    cus["peak_tick"] = int(cusum_norms.argmax() + 1) if n_alive \
        else None
    cus["final_alive_norm"] = float(cusum_norms[-1]) if n_alive \
        else None
    out["_cusum"] = cus
    # Subsequent drift (window-mean changes), >=50 ticks each side.
    def drift(later, earlier, key):
        a, b = out[later], out[earlier]
        if a["n_ticks"] < 50 or b["n_ticks"] < 50:
            return None
        return (np.asarray(a[key]) - np.asarray(b[key])).tolist()
    out["_drift"] = {
        "tilt_1.5-3.5_minus_0.5-1.5": drift("1.5-3.5", "0.5-1.5",
                                             "tilt_mean"),
        "tilt_3.5-7_minus_0.5-1.5": drift("3.5-7", "0.5-1.5",
                                           "tilt_mean"),
        "tilt_3.5-7_minus_1.5-3.5": drift("3.5-7", "1.5-3.5",
                                           "tilt_mean"),
        "com_1.5-3.5_minus_0.5-1.5": drift("1.5-3.5", "0.5-1.5",
                                            "com_mean"),
        "com_3.5-7_minus_0.5-1.5": drift("3.5-7", "0.5-1.5",
                                          "com_mean"),
    }
    # Early-vs-later residual direction cosine within scenario.
    def cos(u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        d = np.linalg.norm(u) * np.linalg.norm(v)
        return float(u @ v / d) if d > 1e-12 else None
    out["_direction_cosine"] = {
        "0.5-1.5_vs_1.5-3.5": cos(out["0.5-1.5"]["resid_mean"],
                                   out["1.5-3.5"]["resid_mean"])
        if out["1.5-3.5"]["n_ticks"] else None,
        "0.5-1.5_vs_3.5-7": cos(out["0.5-1.5"]["resid_mean"],
                                 out["3.5-7"]["resid_mean"])
        if out["3.5-7"]["n_ticks"] else None,
        "0-0.5_vs_0.5-1.5": cos(out["0-0.5"]["resid_mean"],
                                 out["0.5-1.5"]["resid_mean"]),
    }
    return out


def groups_of(traces, scenarios):
    def fell(name, si, h):
        r = traces[(name, si)]
        return r["fallen"] and r["ticks_alive"] <= h
    groups = {"bad_flip": [], "good_flip": [], "both_survive": [],
              "other": []}
    strict = {"bad_flip_3500": [], "good_flip_3500": []}
    for si in range(len(scenarios)):
        bad = any(fell("raw", si, h) and not fell("zero", si, h)
                  for h in (1750, 3500))
        good = any(fell("zero", si, h) and not fell("raw", si, h)
                   for h in (1750, 3500))
        if fell("raw", si, 3500) and not fell("zero", si, 3500):
            strict["bad_flip_3500"].append(si)
        if fell("zero", si, 3500) and not fell("raw", si, 3500):
            strict["good_flip_3500"].append(si)
        if bad:
            groups["bad_flip"].append(si)
        elif good:
            groups["good_flip"].append(si)
        elif not traces[("raw", si)]["fallen"] and \
                not traces[("zero", si)]["fallen"]:
            groups["both_survive"].append(si)
        else:
            groups["other"].append(si)
    return groups, strict


def auc(pos, neg):
    """Mann-Whitney AUC, higher value = more pos-like."""
    if not pos or not neg:
        return None
    score = 0.0
    for p in pos:
        for q in neg:
            score += 1.0 if p > q else 0.5 if p == q else 0.0
    return score / (len(pos) * len(neg))


def dist(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)),
            "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)),
            "min": float(v.min()), "max": float(v.max()),
            "values": v.tolist()}


def cosine(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    d = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / d) if d > 1e-12 else None


def main():
    ev = Evaluator(batch=32)
    theta = np.load(ROOT / "data/residual_es_v5.state.npz")["theta"]
    seeds = list(range(340, 348))
    scenarios = [(d, f, s) for (d, f) in GUARD for s in seeds]
    t0 = time.time()
    traces = run(ev, theta, scenarios)
    outcomes = summarise_outcomes(traces, scenarios)
    faith = faithfulness(traces, scenarios, outcomes)
    base = {
        "probe": "residual DC/CUSUM drift-source diagnosis, "
                 "predeclared metrics (see script docstring)",
        "theta_file": "data/residual_es_v5.state.npz",
        "theta_norm": float(np.linalg.norm(theta)),
        "alpha": ALPHA, "seeds": seeds,
        "note": "consumed selection set, diagnostic only; final "
                "seeds 400-419 untouched; no training",
        "guard_n": len(scenarios), "trial_s": 7.0,
        "outcomes": outcomes, "faithfulness": faith,
        "wall_s": round(time.time() - t0, 1)}
    out_path = ROOT / "data/residual_v5_dc_drift_probe.json"
    if not faith["passed"]:
        base["status"] = "FAITHFULNESS FAILED - metrics not computed"
        out_path.write_text(json.dumps(base, indent=2))
        print("FAITHFULNESS FAILED:", faith["problems"], flush=True)
        sys.exit(2)
    print("faithfulness passed", flush=True)

    # Per-scenario metrics: raw applied (=shadow), zero shadow.
    metrics = {}
    for si in range(len(scenarios)):
        metrics[si] = {
            "scenario": list(scenarios[si]),
            "raw": window_metrics(traces[("raw", si)],
                                  traces[("raw", si)]
                                  ["resid_shadow"]),
            "zero_shadow": window_metrics(
                traces[("zero", si)],
                traces[("zero", si)]["resid_shadow"]),
            "zero_outcome": {k: traces[("zero", si)][k] for k in
                             ("fallen", "ticks_alive", "max_tilt_rad")},
            "raw_outcome": {k: traces[("raw", si)][k] for k in
                            ("fallen", "ticks_alive", "max_tilt_rad")},
        }
    groups, strict = groups_of(traces, scenarios)
    for si in range(len(scenarios)):
        metrics[si]["group"] = next(g for g, idx in groups.items()
                                    if si in idx)

    early_scalars = [
        ("dc_norm_0-0.5", lambda m: m["0-0.5"]["resid_mean_norm"]),
        ("dc_norm_0.5-1.5", lambda m: m["0.5-1.5"]["resid_mean_norm"]),
        ("consistency_0-0.5",
         lambda m: m["0-0.5"]["sign_consistency_agg"]),
        ("consistency_0.5-1.5",
         lambda m: m["0.5-1.5"]["sign_consistency_agg"]),
        ("mean_resid_norm_0-0.5",
         lambda m: m["0-0.5"]["mean_resid_norm"]),
        ("mean_resid_norm_0.5-1.5",
         lambda m: m["0.5-1.5"]["mean_resid_norm"]),
        ("cusum_norm_1.5s", lambda m: m["_cusum"]["1.5s"]["norm"]),
        ("cusum_peak_norm_alive",
         lambda m: m["_cusum"]["peak_norm_alive"]),
    ]
    discrimination = {}
    for variant in ("raw", "zero_shadow"):
        discrimination[variant] = {}
        for label, fn in early_scalars:
            vals = {si: fn(metrics[si][variant])
                    for si in range(len(scenarios))}
            ranked = sorted(vals, key=lambda si: -vals[si])
            discrimination[variant][label] = {
                "by_group": {g: dist([vals[si] for si in idx])
                             for g, idx in groups.items()},
                "auc_bad_vs_both_survive": auc(
                    [vals[si] for si in groups["bad_flip"]],
                    [vals[si] for si in groups["both_survive"]]),
                "auc_bad_vs_good_flip": auc(
                    [vals[si] for si in groups["bad_flip"]],
                    [vals[si] for si in groups["good_flip"]]),
                "bad_ranks_of_40_desc": {
                    str(scenarios[si]): ranked.index(si) + 1
                    for si in groups["bad_flip"]},
            }
    # Paired raw minus zero-shadow early DC norm.
    paired = {}
    for wname in ("0-0.5", "0.5-1.5"):
        diff = {si: metrics[si]["raw"][wname]["resid_mean_norm"]
                - metrics[si]["zero_shadow"][wname]
                ["resid_mean_norm"] for si in range(len(scenarios))}
        paired[wname] = {g: dist([diff[si] for si in idx])
                         for g, idx in groups.items()}

    # Direction consistency of early mean vectors.
    direction = {}
    for wname in ("0-0.5", "0.5-1.5"):
        vecs = {si: metrics[si]["raw"][wname]["resid_mean"]
                for si in range(len(scenarios))}
        centroids = {g: np.mean([vecs[si] for si in idx], axis=0)
                     .tolist() if idx else None
                     for g, idx in groups.items()}
        bad = groups["bad_flip"]
        direction[wname] = {
            "group_centroid_mean_vec": centroids,
            "bad_pairwise_cosine": {
                f"{scenarios[a]} vs {scenarios[b]}":
                cosine(vecs[a], vecs[b])
                for i, a in enumerate(bad) for b in bad[i + 1:]},
            "bad_vs_centroid_cosine": {
                str(scenarios[si]): {
                    g: cosine(vecs[si], centroids[g])
                    for g in ("both_survive", "good_flip")}
                for si in bad},
            "within_group_pairwise_cosine_median": {
                g: dist([cosine(vecs[a], vecs[b])
                         for i, a in enumerate(idx)
                         for b in idx[i + 1:]])["median"]
                if len(idx) > 1 else None
                for g, idx in groups.items()},
        }

    # Per-dim correlation: early DC vs subsequent drift (raw).
    correlations = {}
    contrast_idx = (groups["bad_flip"] + groups["both_survive"]
                    + groups["good_flip"])
    for wname in ("0.5-1.5", "0-0.5"):
        correlations[wname] = {}
        for scope, idx in (("all40", list(range(len(scenarios)))),
                           ("contrast31", contrast_idx)):
            targets = {
                "d_roll": lambda m: (m["_drift"]
                                     ["tilt_1.5-3.5_minus_0.5-1.5"]
                                     or [None, None])[0],
                "d_pitch": lambda m: (m["_drift"]
                                      ["tilt_1.5-3.5_minus_0.5-1.5"]
                                      or [None, None])[1],
                "d_com_x": lambda m: (m["_drift"]
                                      ["com_1.5-3.5_minus_0.5-1.5"]
                                      or [None, None])[0],
                "d_com_y": lambda m: (m["_drift"]
                                      ["com_1.5-3.5_minus_0.5-1.5"]
                                      or [None, None])[1],
            }
            entry = {}
            for tname, tfn in targets.items():
                rs = []
                for d in range(8):
                    xs, ys = [], []
                    for si in idx:
                        y = tfn(metrics[si]["raw"])
                        if y is None:
                            continue
                        xs.append(metrics[si]["raw"][wname]
                                  ["resid_mean"][d])
                        ys.append(y)
                    rs.append(float(np.corrcoef(xs, ys)[0, 1])
                              if len(xs) > 2 and np.std(xs) > 0
                              and np.std(ys) > 0 else None)
                entry[tname] = {"pearson_r_per_dim": rs,
                                "n": len(idx)}
            correlations[wname][scope] = entry

    # Group window summaries (raw): DC trajectory + tilt drift.
    group_windows = {}
    for g, idx in groups.items():
        group_windows[g] = {}
        for wname in WIN_NAMES:
            group_windows[g][wname] = {
                "dc_norm": dist([metrics[si]["raw"][wname]
                                 .get("resid_mean_norm")
                                 for si in idx]),
                "consistency_agg": dist(
                    [metrics[si]["raw"][wname]
                     .get("sign_consistency_agg") for si in idx]),
                "mean_resid_norm": dist(
                    [metrics[si]["raw"][wname]
                     .get("mean_resid_norm") for si in idx]),
                "tilt_mean_roll": dist(
                    [(metrics[si]["raw"][wname].get("tilt_mean")
                      or [None, None])[0] for si in idx]),
                "tilt_mean_pitch": dist(
                    [(metrics[si]["raw"][wname].get("tilt_mean")
                      or [None, None])[1] for si in idx]),
                "tilt_slope_roll": dist(
                    [(metrics[si]["raw"][wname]
                      .get("tilt_slope_rad_s") or [None, None])[0]
                     for si in idx]),
                "tilt_slope_pitch": dist(
                    [(metrics[si]["raw"][wname]
                      .get("tilt_slope_rad_s") or [None, None])[1]
                     for si in idx]),
                "fz_asym_mean": dist(
                    [metrics[si]["raw"][wname].get("fz_asym_mean")
                     for si in idx]),
                "n_ticks": dist([metrics[si]["raw"][wname]
                                 ["n_ticks"] for si in idx]),
            }
        group_windows[g]["_drift_tilt_primary"] = {
            "d_roll": dist([(metrics[si]["raw"]["_drift"]
                             ["tilt_1.5-3.5_minus_0.5-1.5"]
                             or [None, None])[0] for si in idx]),
            "d_pitch": dist([(metrics[si]["raw"]["_drift"]
                              ["tilt_1.5-3.5_minus_0.5-1.5"]
                              or [None, None])[1] for si in idx]),
        }
        group_windows[g]["_direction_cosine_early_vs_1.5-3.5"] = dist(
            [metrics[si]["raw"]["_direction_cosine"]
             ["0.5-1.5_vs_1.5-3.5"] for si in idx])

    result = {
        **base,
        "status": "faithfulness passed; metrics computed",
        "groups": {g: [list(scenarios[si]) for si in idx]
                   for g, idx in groups.items()},
        "groups_strict_3500_sensitivity": {
            g: [list(scenarios[si]) for si in idx]
            for g, idx in strict.items()},
        "discrimination_early": discrimination,
        "paired_raw_minus_zero_shadow_dc_norm": paired,
        "direction_early": direction,
        "correlations_early_dc_vs_drift": correlations,
        "group_windows_raw": group_windows,
        "per_scenario": {str(si): metrics[si]
                         for si in range(len(scenarios))},
        "wall_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        ROOT / "data/residual_v5_dc_drift_traces.npz",
        **{f"{name}|{si}|{k}": traces[(name, si)][k]
           for name in VARIANTS for si in range(len(scenarios))
           for k in ("resid_shadow", "tilt", "com", "foot")},
        scenarios=np.array([str(s) for s in scenarios]))
    print(f"wrote {out_path} wall={result['wall_s']}s", flush=True)
    print("groups:", {g: len(v) for g, v in groups.items()})
    for label, _fn in early_scalars:
        d = discrimination["raw"][label]
        print(label,
              "bad_med=", round(d["by_group"]["bad_flip"]["median"], 5),
              "both_med=",
              round(d["by_group"]["both_survive"]["median"], 5),
              "good_med=",
              round(d["by_group"]["good_flip"]["median"], 5),
              "auc_vs_both=", round(d["auc_bad_vs_both_survive"], 3),
              "auc_vs_good=", round(d["auc_bad_vs_good_flip"], 3),
              "bad_ranks=", d["bad_ranks_of_40_desc"])


if __name__ == "__main__":
    main()
