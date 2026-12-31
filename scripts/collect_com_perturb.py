"""com_v1 perturbation batches: CoM variation beyond normal motion.

User requirement 2026-12-29: the middle model must cope with CoM
changing from active motion, passive motion, mass-distribution
change and body-part loss/failure. Three modes, 12 cells each,
in-place synergy motion + spinal balance (same motion family as the
phase3 collectors), obs_version=2 always:

  mass:    payload on torso {0,3,6,10} kg x payload x-offset
           {-0.12,0,0.12} m (body_ipos shift + mass/inertia), plus
           per-episode segment mass jitter U(0.7,1.3) on leg/arm links.
  passive: sustained external force on pelvis, 4 directions x
           {25,50,75} N, duration 0.8-2.0 s, constant or sinusoidal
           profile, random start tick (drag/collision-like, beyond
           the 0.1-0.3 s pushes of phase3 push batch).
  missing: mid-episode abrupt event at random tick 200-600:
           foot loss (ankle_roll link mass/inertia x0.01 AND foot
           contact geoms disabled; support centre switches to the
           remaining foot), shank loss (knee+ankle links mass x0.01,
           foot contact kept), arm loss (arm links mass x0.01),
           knee/hip torque loss (actuator force range -> 0),
           ankle lock (dof_damping 300). Left/right variants.

Labels: [cell_idx, event_tick, fallen, max_tilt, ep_len, total_mass]
plus per-cell summary. Defaults restored before every episode.
Chunked per cell with atomic partial resume like phase3 collectors.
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
MISSING_TYPES = ["foot_loss", "shank_loss", "arm_loss",
                 "knee_torque_loss", "hip_torque_loss", "ankle_lock"]


def cells_for(mode):
    if mode == "mass":
        return [(f"payload{p}_x{x}", (p, x))
                for p in (0.0, 3.0, 6.0, 10.0) for x in (-0.12, 0.0, 0.12)]
    if mode == "passive":
        return [(f"dir{d}_f{f}", (d, f))
                for d in range(4) for f in (25.0, 50.0, 75.0)]
    return [(f"{t}_{s}", (t, s)) for t in MISSING_TYPES for s in ("left", "right")]


class Defaults:
    def __init__(self, sim):
        m = sim.model
        self.mass = m.body_mass.copy()
        self.inertia = m.body_inertia.copy()
        self.ipos = m.body_ipos.copy()
        self.forcerange = m.actuator_forcerange.copy()
        self.ctrlrange = m.actuator_ctrlrange.copy()
        self.damping = m.dof_damping.copy()
        self.contype = m.geom_contype.copy()
        self.conaffinity = m.geom_conaffinity.copy()

    def restore(self, sim):
        m = sim.model
        m.body_mass[:] = self.mass
        m.body_inertia[:] = self.inertia
        m.body_ipos[:] = self.ipos
        m.actuator_forcerange[:] = self.forcerange
        m.actuator_ctrlrange[:] = self.ctrlrange
        m.dof_damping[:] = self.damping
        m.geom_contype[:] = self.contype
        m.geom_conaffinity[:] = self.conaffinity
        sim.support_weights = (1.0, 1.0)
        sim.data.xfrc_applied[:] = 0.0
        sim._mj.mj_setConst(m, sim.data)


def body_id(sim, name):
    return sim.model.body(name).id


def apply_mass(sim, rng, payload, x_off):
    m = sim.model
    torso = body_id(sim, "torso_link")
    if payload > 0:
        old = m.body_mass[torso]
        # Payload rigidly attached at x_off from torso origin: shift
        # subtree CoM via body_ipos (mass-weighted), scale inertia.
        m.body_ipos[torso, 0] = (m.body_ipos[torso, 0] * old
                                 + x_off * payload) / (old + payload)
        m.body_inertia[torso] *= (old + payload) / old
        m.body_mass[torso] = old + payload
    for i in range(2, m.nbody):
        if i == torso:
            continue
        scale = float(rng.uniform(0.7, 1.3))
        m.body_mass[i] *= scale
        m.body_inertia[i] *= scale
    sim._mj.mj_setConst(m, sim.data)


def apply_missing(sim, kind, side):
    m = sim.model
    if kind == "foot_loss":
        b = body_id(sim, f"{side}_ankle_roll_link")
        m.body_mass[b] *= 0.01
        m.body_inertia[b] *= 0.01
        geoms = sim._foot_geoms["L" if side == "left" else "R"]
        for g in geoms:
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
        sim.support_weights = (0.0, 1.0) if side == "left" else (1.0, 0.0)
    elif kind == "shank_loss":
        for name in (f"{side}_knee_link", f"{side}_ankle_pitch_link",
                     f"{side}_ankle_roll_link"):
            b = body_id(sim, name)
            m.body_mass[b] *= 0.01
            m.body_inertia[b] *= 0.01
    elif kind == "arm_loss":
        for i in range(m.nbody):
            if m.body(i).name.startswith(f"{side}_") and i >= 17:
                m.body_mass[i] *= 0.01
                m.body_inertia[i] *= 0.01
    elif kind in ("knee_torque_loss", "hip_torque_loss"):
        joint = "knee" if kind.startswith("knee") else "hip_pitch"
        a = m.actuator(f"{side}_{joint}_joint").id
        m.actuator_forcerange[a] = 0.0
        m.actuator_ctrlrange[a] = 0.0
        # G1Sim clips leg torque by its cached limit; zero it too.
        leg_idx = list(sim._leg_act).index(a)
        sim._leg_torque_limit[leg_idx] = 0.0
    elif kind == "ankle_lock":
        jid = m.joint(f"{side}_ankle_pitch_joint").id
        m.dof_damping[m.jnt_dofadr[jid]] = 300.0
    sim._mj.mj_setConst(m, sim.data)


def run_episode(sim, balance, rng, mode, cell, max_steps, defaults):
    defaults.restore(sim)
    sim._leg_torque_limit = np.abs(
        defaults.forcerange[sim._leg_act, 1]).astype(np.float32)
    event_tick = -1
    if mode == "mass":
        apply_mass(sim, rng, cell[0], cell[1])
    sim.target_vx = 0.0
    obs = sim.reset()
    n_parts = int(rng.choice([1, 2, 4]))
    frac = float(rng.choice([0.25, 0.5]))
    parts = rng.choice(8, size=n_parts, replace=False)
    freqs = rng.uniform(0.3, 1.0, size=n_parts)
    phases = rng.uniform(0, 2 * np.pi, size=n_parts)
    if mode == "passive":
        direction, force = cell
        ang = direction * np.pi / 2
        fvec = force * np.array([np.cos(ang), np.sin(ang)])
        start = int(rng.integers(100, 400))
        dur = int(rng.uniform(0.8, 2.0) / DT)
        sine = bool(rng.integers(0, 2))
        event_tick = start
    if mode == "missing":
        event_tick = int(rng.integers(200, 600))
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    ep_obs, ep_act = [obs], []
    max_tilt, fallen = 0.0, False
    for t in range(max_steps):
        if mode == "missing" and t == event_tick:
            apply_missing(sim, cell[0], cell[1])
        if mode == "passive":
            if start <= t < start + dur:
                scale = (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * (t - start) * DT)
                         if sine else 1.0)
                sim.data.xfrc_applied[sim._pelvis_id, 0:2] = fvec * scale
            else:
                sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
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
    sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
    ep_obs = np.stack(ep_obs)
    label = [event_tick, int(fallen), max_tilt, len(ep_act),
             float(sim.model.body_mass.sum())]
    return (ep_obs[:-1], np.stack(ep_act),
            np.stack([_next_state_from_obs(o) for o in ep_obs[1:]]),
            label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mass", "passive", "missing"],
                    required=True)
    ap.add_argument("--episodes-per-cell", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = ROOT / args.out
    partial_path = out_path.with_suffix(".partial.npz")
    meta = {"mode": args.mode, "seed": args.seed,
            "episodes_per_cell": args.episodes_per_cell,
            "max_steps": args.max_steps, "com_v1": True}
    cells = cells_for(args.mode)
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
            print(f"resuming partial: {len(done_cells)}/{len(cells)} cells",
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

    for cell_idx, (cell_name, cell) in enumerate(cells):
        if cell_idx in done_cells:
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, cell_idx]))
        sim = G1Sim(seed=args.seed % 100000 + cell_idx,
                    max_steps=args.max_steps, obs_version=2)
        defaults = Defaults(sim)
        falls, com_ranges = 0, []
        for _ in range(args.episodes_per_cell):
            o, a, nxt, label = run_episode(
                sim, balance, rng, args.mode, cell, args.max_steps, defaults)
            all_obs.append(o); all_act.append(a); all_next.append(nxt)
            ep_lens.append(len(a))
            labels.append([cell_idx] + label)
            falls += int(label[1])
            com_ranges.append(o[:, 89:96])
        com_all = np.concatenate(com_ranges)
        cell_stats[cell_name] = {
            "fall_rate": falls / args.episodes_per_cell,
            "com_rel_xy_range": [com_all[:, 0].min().item(),
                                 com_all[:, 0].max().item(),
                                 com_all[:, 1].min().item(),
                                 com_all[:, 1].max().item()],
            "com_vel_max_abs": float(np.abs(com_all[:, 3:5]).max()),
            "capture_max_abs": float(np.abs(com_all[:, 5:7]).max())}
        print(f"{cell_name}: fall {falls}/{args.episodes_per_cell} "
              f"com_x[{com_all[:,0].min():.3f},{com_all[:,0].max():.3f}] "
              f"com_y[{com_all[:,1].min():.3f},{com_all[:,1].max():.3f}]",
              flush=True)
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
