"""com_v1 posture-family batch (user requirement 2026-12-29).

Different postures have different CoM; posture transitions have
dynamic CoM trajectories. Cells (pose offset in obs joint order
[hip_roll,hip_pitch,hip_yaw,knee,ankle_pitch,ankle_roll] x2, applied
as extra_q_offset on top of spinal balance; synergy motion on top):
  stand_h70 / stand_h60  crouch to lower target height
  squat                  deep knee/hip flexion
  sit_approx             hip+knee large flexion, CoM low/back.
                         NO chair contact: labelled approximation,
                         not true sitting.
  lean_fwd / lean_back / lean_side
  single_left / single_right   one leg lifted, single support
  injured_left / injured_right one leg bent/dragging, reduced load
  transition             pose interpolates stand->squat->single->
                         stand over the episode (dynamic CoM path)
Target posture dims obs[96:99] = desired CoM xy + support mode set
per cell (cortex feedforward); target height obs[59] set per cell.
Running/single-leg hopping/handstand are Stage 4 / upper-body scope,
NOT covered here (recorded in preregistration).
Labels: [cell_idx, fallen, max_tilt, ep_len, com_x_mean, com_y_mean,
com_h_mean]. Chunked per cell, atomic partial resume.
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


def pose(leg_l, leg_r=None):
    return np.array(list(leg_l) + list(leg_r if leg_r is not None else leg_l),
                    dtype=np.float32)


STAND = pose([0, 0, 0, 0, 0, 0])
POSES = {
    # name: (offset, target_height, target_com, support_mode)
    "stand_h70": (pose([0, -0.15, 0, 0.30, -0.15, 0]), 0.69, (-0.06, 0.0), 0.0),
    "stand_h60": (pose([0, -0.30, 0, 0.60, -0.30, 0]), 0.65, (-0.19, 0.0), 0.0),
    "squat": (pose([0.05, -0.45, 0, 0.85, -0.40, 0]), 0.60, (-0.20, 0.0), 0.0),
    "sit_approx": (pose([0.05, -0.85, 0, 1.15, -0.30, 0]), 0.52, (-0.25, 0.0), 0.0),
    "lean_fwd": (pose([0, -0.25, 0, 0.10, -0.15, 0]), 0.76, (0.10, 0.0), 0.0),
    "lean_back": (pose([0, 0.18, 0, 0.05, -0.12, 0]), 0.77, (-0.05, 0.0), 0.0),
    "lean_side": (pose([0.15, 0, 0, 0.05, 0, 0.10],
                       [-0.05, 0, 0, 0.15, 0, -0.05]), 0.76, (0.03, 0.08), 0.0),
    "single_left": (pose([0, 0, 0, 0.05, 0, 0],
                         [0.10, -0.45, 0, 0.65, -0.20, 0]),
                    0.78, (0.03, 0.12), 1.0),
    "single_right": (pose([-0.10, -0.45, 0, 0.65, -0.20, 0],
                          [0, 0, 0, 0.05, 0, 0]),
                     0.78, (0.03, -0.12), -1.0),
    "injured_left": (pose([0.08, -0.30, 0, 0.45, -0.15, 0.05],
                          [0, 0, 0, 0.05, 0, 0]),
                     0.74, (0.03, -0.08), -1.0),
    "injured_right": (pose([0, 0, 0, 0.05, 0, 0],
                           [-0.08, -0.30, 0, 0.45, -0.15, -0.05]),
                      0.74, (0.03, 0.08), 1.0),
    "transition": (STAND, 0.79, (0.033, 0.0), 0.0),
}
CELLS = list(POSES.keys())
TRANSITION_SEQ = ["stand_h70", "squat", "stand_h70", "single_left",
                  "stand_h70", "single_right", "stand_h70"]


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def run_episode(sim, balance, rng, name, max_steps):
    offset, height, target_com, mode = POSES[name]
    sim.target_vx = 0.0
    sim.target_height = height
    sim.target_com = target_com
    sim.support_mode = mode
    obs = sim.reset()
    n_parts = int(rng.choice([1, 2]))
    frac = float(rng.choice([0.2, 0.35]))
    parts = rng.choice(8, size=n_parts, replace=False)
    freqs = rng.uniform(0.3, 0.9, size=n_parts)
    phases = rng.uniform(0, 2 * np.pi, size=n_parts)
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    ep_obs, ep_act = [obs], []
    max_tilt, fallen = 0.0, False
    for t in range(max_steps):
        if name == "transition":
            seg = min(int(t / 150), len(TRANSITION_SEQ) - 2)
            a = POSES[TRANSITION_SEQ[seg]]
            b = POSES[TRANSITION_SEQ[seg + 1]]
            w = smoothstep((t - seg * 150) / 150.0)
            cur = (1 - w) * a[0] + w * b[0]
            sim.target_height = float((1 - w) * a[1] + w * b[1])
            sim.target_com = (float((1 - w) * a[2][0] + w * b[2][0]),
                              float((1 - w) * a[2][1] + w * b[2][1]))
            sim.support_mode = float(b[3] if w > 0.5 else a[3])
        else:
            # Ramp into the pose over 1 s (transition trajectory, not
            # a teleport), then hold with synergy motion on top.
            cur = offset * smoothstep(t * DT / 1.0)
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
        offsets = balance.offsets(com, com_vel) + cur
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
    com = ep_obs[:, 89:92]
    label = [int(fallen), max_tilt, len(ep_act),
             float(com[:, 0].mean()), float(com[:, 1].mean()),
             float(com[:, 2].mean())]
    return (ep_obs[:-1], np.stack(ep_act),
            np.stack([_next_state_from_obs(o) for o in ep_obs[1:]]),
            label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-cell", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261232)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = ROOT / args.out
    partial_path = out_path.with_suffix(".partial.npz")
    meta = {"seed": args.seed, "episodes_per_cell": args.episodes_per_cell,
            "max_steps": args.max_steps, "com_v1": True, "posture": True}
    balance = SpinalBalance()
    all_obs, all_act, all_next, ep_lens, labels = [], [], [], [], []
    cell_stats, done_cells = {}, set()
    if partial_path.exists():
        p = np.load(partial_path)
        if json.loads(str(p["meta"])) == meta:
            all_obs, all_act, all_next = [p["obs"]], [p["action"]], \
                [p["next_state"]]
            ep_lens = [int(x) for x in p["episode_lengths"]]
            labels = [list(x) for x in p["episode_labels"]]
            cell_stats = json.loads(str(p["cells"]))
            done_cells = {int(x) for x in p["done_cells"]}
            print(f"resuming partial {len(done_cells)}/{len(CELLS)}",
                  flush=True)

    def save_partial():
        tmp = partial_path.with_suffix(".tmp.npz")
        np.savez(tmp, obs=np.concatenate(all_obs).astype(np.float32),
                 action=np.concatenate(all_act).astype(np.float32),
                 next_state=np.concatenate(all_next).astype(np.float32),
                 episode_lengths=np.array(ep_lens),
                 episode_labels=np.array(labels, dtype=np.float64),
                 done_cells=np.array(sorted(done_cells)),
                 cells=json.dumps(cell_stats), meta=json.dumps(meta))
        os.replace(tmp, partial_path)

    for cell_idx, name in enumerate(CELLS):
        if cell_idx in done_cells:
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, cell_idx]))
        sim = G1Sim(seed=args.seed % 100000 + cell_idx,
                    max_steps=args.max_steps, obs_version=2)
        falls, coms = 0, []
        for _ in range(args.episodes_per_cell):
            o, a, nxt, label = run_episode(sim, balance, rng, name,
                                           args.max_steps)
            all_obs.append(o); all_act.append(a); all_next.append(nxt)
            ep_lens.append(len(a))
            labels.append([cell_idx] + label)
            falls += int(label[0])
            coms.append(o[:, 89:96])
        com = np.concatenate(coms)
        cell_stats[name] = {
            "fall_rate": falls / args.episodes_per_cell,
            "com_mean": com[:, :3].mean(axis=0).tolist(),
            "com_x_range": [float(com[:, 0].min()), float(com[:, 0].max())],
            "com_y_range": [float(com[:, 1].min()), float(com[:, 1].max())],
            "com_h_range": [float(com[:, 2].min()), float(com[:, 2].max())]}
        print(f"{name}: fall {falls}/{args.episodes_per_cell} "
              f"com_mean {np.round(com[:,:3].mean(axis=0),3)}", flush=True)
        done_cells.add(cell_idx)
        save_partial()

    obs = np.concatenate(all_obs).astype(np.float32)
    act = np.concatenate(all_act).astype(np.float32)
    nxt = np.concatenate(all_next).astype(np.float32)
    assert obs.shape[1] == 99 and nxt.shape[1] == 44
    assert np.isfinite(obs).all() and np.isfinite(nxt).all()
    tmp_out = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_out, obs=obs, action=act, next_state=nxt,
                        episode_lengths=np.array(ep_lens),
                        episode_labels=np.array(labels, dtype=np.float64))
    os.replace(tmp_out, out_path)
    partial_path.unlink(missing_ok=True)
    summary = {"episodes": len(ep_lens), "ticks": int(len(obs)),
               "cells": cell_stats, "meta": meta}
    (ROOT / args.out.replace(".npz", "_summary.json")).write_text(
        json.dumps(summary, indent=2))
    print(f"saved {args.out}: {len(ep_lens)} episodes, {len(obs)} ticks")


if __name__ == "__main__":
    main()
