"""Teacher-label push data for inverse-head training (2026-12-22).

Why: audit (data/shadow_comparison_and_inverse_prep.md) found v3 action
labels are scripted sinusoidal excitation; the spinal balance recovery
offsets went through extra_q_offset and were never recorded, so cloning
v3 actions would teach imitation of excitation, not recovery.

This collector reruns the phase-3 push scenarios (8 directions x
{20,45,80} N, same jitter/duration/start distributions, spinal balance
on, CPG off) and additionally records, per tick:
  teacher_offset   (12,) spinal balance joint offsets actually applied
  teacher_synergy  (8,)  0.5 + pinv(SYNERGY_MATRIX) @ teacher_offset
                         (least-squares projection; NOT clipped, so the
                         audit can report how often it leaves [0,1])
  teacher_resid    (1,)  ||M @ (teacher_synergy-0.5) - teacher_offset||
Excitation action is stored separately in `action` as before, so label
choices stay open downstream:
  - synergy-only teacher:      teacher_synergy
  - total issued synergy:      action[0:8] + teacher_synergy - 0.5
  - raw 12-dim teacher:        teacher_offset
Chunked per cell with atomic partial checkpoint; per-cell seeds so
resume == uninterrupted. New default seed (not the v3 push seed) so
episodes are fresh draws, not duplicates of g1_phase3_push_v1.

Pilot: .venv-mujoco/bin/python scripts/collect_teacher_push.py \
    --episodes-per-cell 1 --out data/g1_teacher_push_pilot.npz
Full:  --episodes-per-cell 25 --out data/g1_teacher_push_v1.npz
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
from sim.spinal_mapping import SYNERGY_MATRIX  # noqa: E402
from scripts.collect_mujoco_data import _next_state_from_obs  # noqa: E402

DT = 0.002
DIRS = [(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4]
FORCES = [20.0, 45.0, 80.0]
PINV = np.linalg.pinv(SYNERGY_MATRIX)  # (8, 12)


def run_episode(sim, balance, rng, dir_idx, force0, max_steps):
    sim.target_vx = 0.0
    obs = sim.reset()
    dx, dy = DIRS[dir_idx]
    force = float(np.clip(force0 * rng.uniform(0.8, 1.2), 10.0, 150.0))
    dur = float(rng.uniform(0.1, 0.3))
    start = float(rng.uniform(0.4, 0.8))
    n_parts = int(rng.choice([0, 2]))
    parts = rng.choice(8, size=n_parts, replace=False) if n_parts else []
    freqs = rng.uniform(0.3, 1.0, size=n_parts)
    phases = rng.uniform(0, 2 * np.pi, size=n_parts)
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    ep_obs, ep_act, ep_off = [obs], [], []
    max_tilt, fallen = 0.0, False
    for t in range(max_steps):
        act = np.zeros(27, dtype=np.float32)
        act[0:8] = 0.5
        act[8:16] = 1.2
        act[16:24] = 1.0
        ramp = min(1.0, t * DT / 1.0)
        for k, p in enumerate(parts):
            act[p] = 0.5 + ramp * 0.5 * 0.25 * np.sin(
                2 * np.pi * freqs[k] * t * DT + phases[k])
        ts = t * DT
        if start <= ts < start + dur:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = [
                force * dx, force * dy, 0.0]
        else:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        com_vel = (com - prev_com) / DT
        prev_com = com
        offsets = balance.offsets(com, com_vel)
        obs_next, _r, done, info = sim.step(
            act, extra_q_offset=offsets, cpg_scale=0.0)
        ep_obs.append(obs_next)
        ep_act.append(act)
        ep_off.append(np.asarray(offsets, dtype=np.float32))
        max_tilt = max(max_tilt, abs(float(obs_next[36])),
                       abs(float(obs_next[37])))
        if info["fallen"]:
            fallen = True
            break
        if done:
            break
    sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
    ep_obs = np.stack(ep_obs)
    label = [dir_idx, force, dur, start, n_parts, int(fallen),
             max_tilt, len(ep_act)]
    return (ep_obs[:-1], np.stack(ep_act),
            np.stack([_next_state_from_obs(o) for o in ep_obs[1:]]),
            np.stack(ep_off), label)


def teacher_fields(offsets):
    """(N,12) offsets -> synergy labels (N,8) and residual norms (N,1)."""
    dev = offsets.astype(np.float64) @ PINV.T          # (N,8)
    resid = np.linalg.norm(dev @ SYNERGY_MATRIX.T
                           - offsets.astype(np.float64), axis=1)
    return (0.5 + dev).astype(np.float32), resid.astype(np.float32)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-cell", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out", default="data/g1_teacher_push_v1.npz")
    args = ap.parse_args()

    out_path = ROOT / args.out
    partial_path = out_path.with_suffix(".partial.npz")
    meta = {"seed": args.seed,
            "episodes_per_cell": args.episodes_per_cell,
            "max_steps": args.max_steps}
    balance = SpinalBalance()
    keys = ["obs", "action", "next_state", "teacher_offset"]
    store = {k: [] for k in keys}
    ep_lens, labels = [], []
    cells, done_cells = {}, set()
    if partial_path.exists():
        p = np.load(partial_path)
        if json.loads(str(p["meta"])) == meta:
            for k in keys:
                store[k] = [p[k]]
            ep_lens = [int(x) for x in p["episode_lengths"]]
            labels = [list(x) for x in p["episode_labels"]]
            cells = json.loads(str(p["cells"]))
            done_cells = {int(x) for x in p["done_cells"]}
            print(f"resuming partial: {len(done_cells)}/24 cells, "
                  f"{len(ep_lens)} episodes", flush=True)
        else:
            print("partial meta mismatch, starting fresh", flush=True)

    def save_partial():
        tmp = partial_path.with_suffix(".tmp.npz")
        np.savez(tmp,
                 **{k: np.concatenate(store[k]).astype(np.float32)
                    for k in keys},
                 episode_lengths=np.array(ep_lens),
                 episode_labels=np.array(labels, dtype=np.float64),
                 done_cells=np.array(sorted(done_cells)),
                 cells=json.dumps(cells), meta=json.dumps(meta))
        os.replace(tmp, partial_path)

    cell_idx = -1
    for dir_idx in range(8):
        for force0 in FORCES:
            cell_idx += 1
            if cell_idx in done_cells:
                continue
            rng = np.random.default_rng(
                np.random.SeedSequence([args.seed, cell_idx]))
            sim = G1Sim(seed=args.seed % 100000 + cell_idx,
                        max_steps=args.max_steps)
            falls, tilts = 0, []
            for _ in range(args.episodes_per_cell):
                o, a, nxt, off, label = run_episode(
                    sim, balance, rng, dir_idx, force0, args.max_steps)
                store["obs"].append(o)
                store["action"].append(a)
                store["next_state"].append(nxt)
                store["teacher_offset"].append(off)
                ep_lens.append(len(a)); labels.append(label)
                falls += int(label[5]); tilts.append(label[6])
            cells[f"d{dir_idx}_f{int(force0)}"] = {
                "fall_rate": falls / args.episodes_per_cell,
                "max_tilt_mean": round(float(np.mean(tilts)), 4),
                "max_tilt_max": round(float(np.max(tilts)), 4)}
            print(f"dir={dir_idx} force~{force0:.0f}N: fall "
                  f"{falls}/{args.episodes_per_cell} "
                  f"tilt_max {np.max(tilts):.3f}", flush=True)
            done_cells.add(cell_idx)
            save_partial()

    arrays = {k: np.concatenate(store[k]).astype(np.float32) for k in keys}
    syn, resid = teacher_fields(arrays["teacher_offset"])
    arrays["teacher_synergy"] = syn
    arrays["teacher_resid"] = resid
    for k, v in arrays.items():
        assert np.isfinite(v).all(), k
    tmp_out = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_out, **arrays,
        episode_lengths=np.array(ep_lens),
        episode_labels=np.array(labels, dtype=np.float64))
    os.replace(tmp_out, out_path)
    partial_path.unlink(missing_ok=True)
    labels_arr = np.array(labels, dtype=np.float64)
    summary = {"episodes": len(ep_lens), "ticks": int(len(arrays["obs"])),
               "fall_rate": float(labels_arr[:, 5].mean()),
               "teacher_synergy_min": float(syn.min()),
               "teacher_synergy_max": float(syn.max()),
               "teacher_synergy_outside_01_frac":
                   float(((syn < 0) | (syn > 1)).mean()),
               "teacher_resid_median": float(np.median(resid)),
               "teacher_resid_p99": float(np.percentile(resid, 99)),
               "cells": cells, "meta": meta}
    (ROOT / args.out.replace(".npz", "_summary.json")).write_text(
        json.dumps(summary, indent=2))
    print(f"saved {args.out}: {len(ep_lens)} episodes, "
          f"{len(arrays['obs'])} ticks, fall_rate "
          f"{summary['fall_rate']:.3f}, synergy range "
          f"[{syn.min():.3f},{syn.max():.3f}], outside[0,1] "
          f"{summary['teacher_synergy_outside_01_frac']:.4f}, resid "
          f"median {summary['teacher_resid_median']:.4f} p99 "
          f"{summary['teacher_resid_p99']:.4f}", flush=True)


if __name__ == "__main__":
    main()
