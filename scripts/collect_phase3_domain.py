"""Phase 3 batch 3: domain-randomization data (G1, Stage 3).

Plan: data/phase3_data_expansion_plan.md batch 3. Per episode:
geom sliding-friction scale and body mass/inertia scale by cell,
leg joint damping (model dof_damping, default 0; PD kd~16 for
scale) sampled U(0,2), then in-place synergy motion
(n_parts {1,2,4}, frac {0.25,0.5}), spinal balance on, CPG off,
target_vx 0. Domain params are NOT in obs (robustness training);
per-episode labels record them for grouped analysis. Defaults
restored before each episode; randomization applied before reset
so settle steps run under randomized dynamics.
Cells: friction {0.5,1.0,1.5} x mass {0.85,1.0,1.15}.
Chunked per cell, atomic partial, per-cell seeds.
Pilot: --episodes-per-cell 2 --seed 20261222 --out data/g1_phase3_domain_pilot.npz
Full:  --episodes-per-cell 40 --seed 20261223 --out data/g1_phase3_domain_v1.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.g1_sim import G1Sim  # noqa: E402
from sim.spinal_balance import SpinalBalance  # noqa: E402
from scripts.collect_mujoco_data import _next_state_from_obs  # noqa: E402

DT = 0.002
FRICTION_SCALES = [0.5, 1.0, 1.5]
MASS_SCALES = [0.85, 1.0, 1.15]


def run_episode(sim, balance, rng, friction_scale, mass_scale, max_steps,
                defaults):
    fric0, mass0, inertia0 = defaults
    damping = float(rng.uniform(0.0, 2.0))
    sim.model.geom_friction[:, 0] = fric0[:, 0] * friction_scale
    sim.model.body_mass[:] = mass0 * mass_scale
    sim.model.body_inertia[:] = inertia0 * mass_scale
    sim.model.dof_damping[:] = 0.0
    sim.model.dof_damping[sim._leg_dof] = damping
    sim._mj.mj_setConst(sim.model, sim.data)
    sim.target_vx = 0.0
    obs = sim.reset()
    n_parts = int(rng.choice([1, 2, 4]))
    frac = float(rng.choice([0.25, 0.5]))
    parts = rng.choice(8, size=n_parts, replace=False)
    freqs = rng.uniform(0.3, 1.0, size=n_parts)
    phases = rng.uniform(0, 2 * np.pi, size=n_parts)
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    ep_obs, ep_act = [obs], []
    max_tilt, fallen = 0.0, False
    for t in range(max_steps):
        act = np.zeros(27, dtype=np.float32)
        act[0:8] = 0.5
        act[8:16] = 1.2
        act[16:24] = 1.0
        ramp = min(1.0, t * DT / 1.0)
        for k, p in enumerate(parts):
            act[p] = 0.5 + ramp * 0.5 * frac * np.sin(
                2 * np.pi * freqs[k] * t * DT + phases[k])
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        com_vel = (com - prev_com) / DT
        prev_com = com
        offsets = balance.offsets(com, com_vel)
        obs_next, _r, done, info = sim.step(
            act, extra_q_offset=offsets, cpg_scale=0.0)
        ep_obs.append(obs_next)
        ep_act.append(act)
        max_tilt = max(max_tilt, abs(float(obs_next[36])),
                       abs(float(obs_next[37])))
        if info["fallen"]:
            fallen = True
            break
        if done:
            break
    ep_obs = np.stack(ep_obs)
    label = [friction_scale, mass_scale, damping,
             float(sim.model.body_mass.sum()), 0.0, n_parts, frac,
             int(fallen), max_tilt, len(ep_act)]
    return (ep_obs[:-1], np.stack(ep_act),
            np.stack([_next_state_from_obs(o) for o in ep_obs[1:]]),
            label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-cell", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", default="data/g1_phase3_domain_v1.npz")
    ap.add_argument("--com-v1", action="store_true", help="obs_version=2 CoM dims")
    args = ap.parse_args()

    out_path = ROOT / args.out
    partial_path = out_path.with_suffix(".partial.npz")
    meta = {"seed": args.seed,
            "episodes_per_cell": args.episodes_per_cell,
            "max_steps": args.max_steps, "com_v1": bool(args.com_v1)}
    balance = SpinalBalance()
    all_obs, all_act, all_next, ep_lens, labels = [], [], [], [], []
    cells, done_cells = {}, set()
    if partial_path.exists():
        p = np.load(partial_path)
        if json.loads(str(p["meta"])) == meta:
            all_obs, all_act, all_next = [p["obs"]], [p["action"]], \
                [p["next_state"]]
            ep_lens = [int(x) for x in p["episode_lengths"]]
            labels = [list(x) for x in p["episode_labels"]]
            cells = json.loads(str(p["cells"]))
            done_cells = {int(x) for x in p["done_cells"]}
            print(f"resuming partial: {len(done_cells)}/9 cells, "
                  f"{len(ep_lens)} episodes", flush=True)
        else:
            print("partial meta mismatch, starting fresh", flush=True)

    def save_partial():
        tmp = partial_path.with_suffix(".tmp.npz")
        np.savez(tmp,
                 obs=np.concatenate(all_obs).astype(np.float32),
                 action=np.concatenate(all_act).astype(np.float32),
                 next_state=np.concatenate(all_next).astype(np.float32),
                 episode_lengths=np.array(ep_lens),
                 episode_labels=np.array(labels, dtype=np.float64),
                 done_cells=np.array(sorted(done_cells)),
                 cells=json.dumps(cells), meta=json.dumps(meta))
        os.replace(tmp, partial_path)

    cell_idx = -1
    for friction_scale in FRICTION_SCALES:
        for mass_scale in MASS_SCALES:
            cell_idx += 1
            if cell_idx in done_cells:
                continue
            rng = np.random.default_rng(
                np.random.SeedSequence([args.seed, cell_idx]))
            sim = G1Sim(seed=args.seed % 100000 + cell_idx,
                        max_steps=args.max_steps,
                        obs_version=2 if args.com_v1 else 1)
            defaults = (sim.model.geom_friction.copy(),
                        sim.model.body_mass.copy(),
                        sim.model.body_inertia.copy())
            falls, tilts = 0, []
            for _ in range(args.episodes_per_cell):
                o, a, nxt, label = run_episode(
                    sim, balance, rng, friction_scale, mass_scale,
                    args.max_steps, defaults)
                all_obs.append(o); all_act.append(a); all_next.append(nxt)
                ep_lens.append(len(a)); labels.append(label)
                falls += int(label[7]); tilts.append(label[8])
            cells[f"f{friction_scale}_m{mass_scale}"] = {
                "fall_rate": falls / args.episodes_per_cell,
                "max_tilt_mean": round(float(np.mean(tilts)), 4),
                "max_tilt_max": round(float(np.max(tilts)), 4)}
            print(f"friction={friction_scale} mass={mass_scale}: fall "
                  f"{falls}/{args.episodes_per_cell} "
                  f"tilt_max {np.max(tilts):.3f}", flush=True)
            done_cells.add(cell_idx)
            save_partial()

    obs = np.concatenate(all_obs).astype(np.float32)
    act = np.concatenate(all_act).astype(np.float32)
    nxt = np.concatenate(all_next).astype(np.float32)
    assert np.isfinite(obs).all() and np.isfinite(act).all() \
        and np.isfinite(nxt).all()
    tmp_out = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_out, obs=obs, action=act, next_state=nxt,
        episode_lengths=np.array(ep_lens),
        episode_labels=np.array(labels, dtype=np.float64))
    os.replace(tmp_out, out_path)
    partial_path.unlink(missing_ok=True)
    summary = {"episodes": len(ep_lens), "ticks": int(len(obs)),
               "cells": cells, "meta": meta}
    (ROOT / args.out.replace(".npz", "_summary.json")).write_text(
        json.dumps(summary, indent=2))
    print(f"saved {args.out}: {len(ep_lens)} episodes, {len(obs)} ticks")


if __name__ == "__main__":
    main()
