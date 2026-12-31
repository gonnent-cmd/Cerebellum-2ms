"""Phase 3 batch 5: target-diversity babbling data (G1, Stage 3).

Plan: data/phase3_data_expansion_plan.md batch 5. Target vx cells
{-0.3,-0.15,0,0.15,0.3,0.5} m/s (slow/backward included; full
displacement remains Stage 4). Lateral target vy is NOT encodable
in the 89-dim obs (target block is [vx,0,0,height,sin,cos]), so it
is not faked here; lateral variation enters only via foot-place
action noise. Behaviour per episode: in-place sinusoidal synergy motion
(n_parts {2,4}, frac {0.25,0.4}, as batches 1-4; pilot1 with
full babbling stiffness/damping jitter fell 17/18 with achieved
vx negative in every cell, so gains stay fixed 1.2/1.0 and only
small smoothed foot-place noise is added) + spinal balance +
CPG gait whose
scale ramps with |target_vx| and whose phase direction follows the
target sign via action[24] (net phase rate = 2*pi*1.2*DT +
action[24]; backward sets action[24] ~= -2*base, zero freezes it).
Chunked per cell, atomic partial, per-cell seeds.
Pilot: --episodes-per-cell 3 --seed 20261226 --out data/g1_phase3_target_pilot.npz
Full:  --episodes-per-cell 60 --seed 20261227 --out data/g1_phase3_target_v1.npz
Labels: target_vx, cpg_scale, net_phase_rate, fallen, max_tilt,
length, achieved_vx_mean.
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
BASE_PHASE_RATE = 2 * np.pi * 1.2 * DT  # per tick, in _apply_action
TARGET_CELLS = [-0.3, -0.15, 0.0, 0.15, 0.3, 0.5]


def run_episode(sim, balance, rng, target_vx, max_steps):
    # Lean the spinal CoM home toward the target direction (within
    # support polygon) so target sign correlates with body lean/drift
    # while staying in-place (Stage 3); displacement is Stage 4.
    balance.com_home = np.array([0.033 + 0.1 * target_vx, 0.0])
    sim.target_vx = float(target_vx)
    obs = sim.reset()
    cpg_scale = min(1.0, abs(target_vx) / 0.3) if target_vx else 0.0
    # Net phase rate: +base forward, -base backward, 0 at rest.
    net_rate = np.sign(target_vx) * BASE_PHASE_RATE
    phase_action = float(net_rate - BASE_PHASE_RATE)
    n_parts = int(rng.choice([2, 4]))
    frac = float(rng.choice([0.25, 0.4]))
    parts = rng.choice(8, size=n_parts, replace=False)
    freqs = rng.uniform(0.3, 1.0, size=n_parts)
    phases = rng.uniform(0, 2 * np.pi, size=n_parts)
    foot_place = np.zeros(2)
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    ep_obs, ep_act = [obs], []
    max_tilt, fallen = 0.0, False
    for t in range(max_steps):
        act = np.zeros(27, dtype=np.float32)
        act[0:8] = 0.5
        act[8:16] = 1.2
        act[16:24] = 1.0
        ramp0 = min(1.0, t * DT / 1.0)
        for k, p in enumerate(parts):
            act[p] = 0.5 + ramp0 * 0.5 * frac * np.sin(
                2 * np.pi * freqs[k] * t * DT + phases[k])
        foot_place = 0.98 * foot_place + 0.02 * np.clip(
            0.05 * rng.standard_normal(2), -0.1, 0.1)
        act[25:27] = foot_place
        act[24] = np.clip(phase_action + 0.002 * rng.standard_normal(),
                          -0.05, 0.05)
        ramp = min(1.0, t * DT / 1.0)
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        com_vel = (com - prev_com) / DT
        prev_com = com
        offsets = balance.offsets(com, com_vel)
        obs_next, _r, done, info = sim.step(
            act, extra_q_offset=offsets, cpg_scale=ramp * cpg_scale)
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
    label = [target_vx, cpg_scale, float(net_rate), int(fallen),
             max_tilt, len(ep_act), float(ep_obs[:-1, 39].mean())]
    return (ep_obs[:-1], np.stack(ep_act),
            np.stack([_next_state_from_obs(o) for o in ep_obs[1:]]),
            label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-cell", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--out", default="data/g1_phase3_target_v1.npz")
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
            print(f"resuming partial: {len(done_cells)}/"
                  f"{len(TARGET_CELLS)} cells, {len(ep_lens)} episodes",
                  flush=True)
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

    for cell_idx, target_vx in enumerate(TARGET_CELLS):
        if cell_idx in done_cells:
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, cell_idx]))
        sim = G1Sim(seed=args.seed % 100000 + cell_idx,
                    max_steps=args.max_steps,
                        obs_version=2 if args.com_v1 else 1)
        falls, tilts, achieved = 0, [], []
        for _ in range(args.episodes_per_cell):
            o, a, nxt, label = run_episode(
                sim, balance, rng, target_vx, args.max_steps)
            all_obs.append(o); all_act.append(a); all_next.append(nxt)
            ep_lens.append(len(a)); labels.append(label)
            falls += int(label[3]); tilts.append(label[4])
            achieved.append(label[6])
        cells[f"vx{target_vx:+.2f}"] = {
            "fall_rate": falls / args.episodes_per_cell,
            "max_tilt_mean": round(float(np.mean(tilts)), 4),
            "max_tilt_max": round(float(np.max(tilts)), 4),
            "achieved_vx_mean": round(float(np.mean(achieved)), 4)}
        print(f"target_vx={target_vx:+.2f}: fall "
              f"{falls}/{args.episodes_per_cell} "
              f"tilt_max {np.max(tilts):.3f} "
              f"achieved_vx {np.mean(achieved):+.3f}", flush=True)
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
