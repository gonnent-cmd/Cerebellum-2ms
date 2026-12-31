"""Diagnostic probe (2026-12-24): can slow residual adaptation stop the
late guard drift of theta v5 without retraining?

Overnight diagnosis: v5's two new guard falls were late (ticks
1181/1747 of 1750), i.e. slow drift, not push response. Hypothesis:
the residual carries a quasi-constant bias component that integrates
into posture drift; subtracting a slow EMA of the residual (high-pass,
tau 0.5 s / 1.5 s) keeps the transient correction and removes the
bias. Variants predeclared before running: zero, v5 raw, v5+hp0.5,
v5+hp1.5. No other taus/gates tried in this probe.

Scenarios are the CONSUMED v5 selection set (frontier seeds 340-347,
guard all seeds): diagnostic only, cannot promote anything. Final
seeds 400-419 untouched. Guard runs extended to 7 s to test whether
raw drift keeps producing falls past the 3.5 s audit horizon and
whether high-pass prevents them; frontier stays at 3.5 s (benefit
retention check). Falls by tick 1750 in the guard run replicate the
selection audit (raw guard falls 11/40, bad flips stand/341 and
-x50/346) as a faithfulness check.

Run: PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/residual_adapt_probe.py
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

from residual_es import (ALPHA, CKPT, DIRECTIONS, DT, FRONTIER, GUARD,
                         PUSH_DURATION_S, Evaluator, norm_scenario)

VARIANTS = [("zero", None), ("raw", None), ("hp0.5", 0.5), ("hp1.5", 1.5)]


def run(ev, theta, scenarios, trial_s, batch=32):
    """Like Evaluator.evaluate but per-variant residual transform.
    Returns {(variant, scenario_idx): detail}."""
    import torch
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance

    max_ticks = int(trial_s / DT)
    jobs = [(vi, si) for vi in range(len(VARIANTS))
            for si in range(len(scenarios))]
    details = {}
    obs_mean, obs_std = ev.norm["obs_mean"], ev.norm["obs_std"]
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        B = len(chunk)
        sims, balances, obs_list = [], [], []
        for vi, si in chunk:
            sc = norm_scenario(scenarios[si])
            sim = G1Sim(seed=sc["seed"], max_steps=max_ticks)
            sim.target_vx = 0.0
            sims.append(sim)
            balances.append(SpinalBalance())
            obs_list.append(sim.reset())
        theta_t = torch.from_numpy(np.stack([
            np.zeros_like(theta) if VARIANTS[vi][0] == "zero" else theta
            for vi, si in chunk]).astype(np.float32))
        prev_com = [s.data.subtree_com[s._pelvis_id][:2].copy()
                    for s in sims]
        ema = np.zeros((B, 8))
        tilt_max = np.zeros(B)
        alive = np.ones(B, dtype=bool)
        fallen = np.zeros(B, dtype=bool)
        ticks_alive = np.full(B, max_ticks)
        hidden = None
        with torch.no_grad():
            for t in range(max_ticks):
                if not alive.any():
                    break
                obs_arr = np.stack(obs_list)
                x = np.clip((obs_arr - obs_mean) / obs_std, -10, 10)
                xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(1)
                state, hidden = ev.model.trunk_state(xt, hidden)
                s = state[:, 0, :]
                aug = torch.cat([s, torch.ones(B, 1)], dim=1)
                raw = torch.einsum("bij,bj->bi", theta_t, aug)
                resid = (ALPHA * (torch.sigmoid(raw) - 0.5)).numpy()
                ts = t * DT
                for b in range(B):
                    if not alive[b]:
                        continue
                    vi, si = chunk[b]
                    tau = VARIANTS[vi][1]
                    r = resid[b].astype(np.float64)
                    if tau is not None:
                        ema[b] += (DT / tau) * (r - ema[b])
                        r = r - ema[b]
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
                    tilt_max[b] = max(tilt_max[b], abs(float(obs[36])),
                                      abs(float(obs[37])))
                    if info["fallen"]:
                        fallen[b] = True
                        alive[b] = False
                        ticks_alive[b] = t + 1
                    elif done:
                        alive[b] = False
        for b, (vi, si) in enumerate(chunk):
            details[(VARIANTS[vi][0], si)] = {
                "scenario": list(scenarios[si]),
                "fallen": bool(fallen[b]),
                "ticks_alive": int(ticks_alive[b]),
                "max_tilt_rad": round(float(tilt_max[b]), 4)}
    return details


def summarise(details, scenarios, horizons):
    out = {}
    for name, _tau in VARIANTS:
        rows = [details[(name, si)] for si in range(len(scenarios))]
        zero = [details[("zero", si)] for si in range(len(scenarios))]
        entry = {"max_tilt_median": round(float(np.median(
            [r["max_tilt_rad"] for r in rows])), 4)}
        for h in horizons:
            fell = [r["fallen"] and r["ticks_alive"] <= h for r in rows]
            zfell = [r["fallen"] and r["ticks_alive"] <= h for r in zero]
            entry[f"falls_by_{h}"] = int(sum(fell))
            entry[f"bad_flips_by_{h}"] = [
                rows[i]["scenario"] + [rows[i]["ticks_alive"]]
                for i in range(len(rows)) if fell[i] and not zfell[i]]
            entry[f"good_flips_by_{h}"] = int(sum(
                1 for i in range(len(rows)) if zfell[i] and not fell[i]))
        out[name] = entry
    return out


def main():
    ev = Evaluator(batch=32)
    theta = np.load(ROOT / "data/residual_es_v5.state.npz")["theta"]
    seeds = list(range(340, 348))
    guard = [(d, f, s) for (d, f) in GUARD for s in seeds]
    frontier = [(d, f, s) for (d, f) in FRONTIER for s in seeds]
    t0 = time.time()
    g = run(ev, theta, guard, trial_s=7.0)
    print(f"guard 7s done {time.time()-t0:.0f}s", flush=True)
    f = run(ev, theta, frontier, trial_s=3.5)
    print(f"frontier 3.5s done {time.time()-t0:.0f}s", flush=True)
    result = {
        "probe": "residual high-pass adaptation, predeclared taus 0.5/1.5",
        "theta_file": "data/residual_es_v5.state.npz",
        "theta_norm": float(np.linalg.norm(theta)),
        "seeds": seeds, "note": "consumed selection set, diagnostic only",
        "guard_n": len(guard), "guard_trial_s": 7.0,
        "guard": summarise(g, guard, [1750, 3500]),
        "frontier_n": len(frontier), "frontier_trial_s": 3.5,
        "frontier": summarise(f, frontier, [1750]),
        "guard_rows": {f"{k[0]}|{k[1]}": v for k, v in g.items()},
        "frontier_rows": {f"{k[0]}|{k[1]}": v for k, v in f.items()},
        "wall_s": round(time.time() - t0, 1)}
    out = ROOT / "data/residual_v5_adapt_probe.json"
    out.write_text(json.dumps(result, indent=2))
    for section in ("guard", "frontier"):
        print(section)
        for name, entry in result[section].items():
            print(" ", name, entry)


if __name__ == "__main__":
    main()
