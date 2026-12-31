"""Route-b residual correction pilot (2026-12-22).

Oracle fusion eval (data/inverse_label_decision.md) vetoed cloning the
spinal teacher in synergy space. This script trains ONLY the synergy-8
rows of the inverse head of the frozen 5.7M model, as a bounded
residual on top of the always-on spinal balance controller:

    synergy = 0.5 + alpha * (sigmoid(theta @ [state; 1]) - 0.5),
    alpha = 0.3, theta init 0  =>  baseline is exactly spinal_only.

Stiffness/damping/CPG/foot-placement stay at neutral (1.2/1.0/0/0);
the spinal offset is always applied via extra_q_offset (veto intact).
No teacher labels: fitness is outcome only (fall, tilt integral,
survival) on push scenarios near the spinal fall frontier, with
in-envelope guard scenarios. Optimiser: ARS-style antithetic
evolution strategies over theta (8 x 129 = 1032 params), common
random numbers (same scenarios/seeds for +eps and -eps; sim is
deterministic given seed, so paired differences are exact).

Rollouts are batched: B sims step in lockstep, one batched trunk
forward per tick (model runs every 2 ms tick, no holding).

Modes:
  --self-test            numpy/torch-free checks of fitness/update math
  --pilot                measure tick rate + perturbation signal/noise
  --train --gens N       ARS generations, checkpoint per generation,
                         resumable (state file next to --out)
  --eval --theta-file F  paired eval of theta vs zero on a grid

Run (mujoco+torch): PYTHONPATH=.venv-mujoco/lib/python3.12/site-packages \
    .venv-torch/bin/python scripts/residual_es.py --pilot
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DT = 0.002
PUSH_START_S = 1.0
PUSH_DURATION_S = 0.2
TRIAL_S = 3.5
ALPHA = 0.3
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0),
              "+y": (0.0, 1.0), "-y": (0.0, -1.0), "stand": (0.0, 0.0)}
ENVELOPE = {"+x": 75.0, "-x": 50.0, "+y": 75.0, "-y": 150.0}
CKPT = "checkpoints/g1_mid_stage3_v3_best.pt"

# Frontier forces sit between the last surviving and first falling
# oracle-grid forces per direction (+x/+y: 75 ok, 100 fall; -x: 50 ok,
# 75 fall; -y: mixed from 75). Guard forces are safely in-envelope.
FRONTIER = [("+x", 90.0), ("-x", 70.0), ("+y", 90.0), ("-y", 100.0)]  # -x raised from 65 after pilot (both seeds tilt ~0.056)
GUARD = [("+x", 50.0), ("-x", 50.0), ("+y", 50.0), ("-y", 50.0),
         ("stand", 0.0)]


def trial_cost(fallen: bool, tilt: np.ndarray, ticks_alive: int,
               max_ticks: int, resid_ms: float) -> float:
    """Outcome cost, lower better. tilt: per-tick max(|roll|,|pitch|)
    while alive. resid_ms: mean squared synergy deviation from 0.5."""
    tc = np.clip(tilt, 0.0, 0.6)
    return float(2.0 * fallen
                 + 3.0 * (tc.mean() if len(tc) else 0.6)
                 + 0.5 * (tc.max() if len(tc) else 0.6)
                 - 0.5 * (ticks_alive / max_ticks)
                 + 0.5 * resid_ms)


def ars_update(theta, eps_list, costs_plus, costs_minus, sigma, step,
               top_b, max_delta_norm=1.0):
    """ARS V2 update on costs (lower better). Returns (new_theta, info).

    Directions ranked by min(cost+, cost-); top_b kept. Gradient uses
    cost differences normalised by the std of all kept costs.
    """
    cp = np.asarray(costs_plus, dtype=np.float64)
    cm = np.asarray(costs_minus, dtype=np.float64)
    order = np.argsort(np.minimum(cp, cm))[:top_b]
    kept_costs = np.concatenate([cp[order], cm[order]])
    std = kept_costs.std()
    if std < 1e-12:
        return theta, {"kept": order.tolist(), "cost_std": float(std),
                       "grad_norm": 0.0, "skipped": True}
    grad = np.zeros_like(theta)
    for i in order:
        grad += (cp[i] - cm[i]) * eps_list[i]
    grad /= (top_b * sigma)
    # Descent on cost; step scaled by 1/std as in ARS (reward form).
    delta = -step / std * grad
    # Trust region: in 1032 dims the raw ARS delta norm at step=0.02 was
    # ~10.5/gen (perturbation norm sigma*sqrt(1032) ~= 1.3), saturating
    # the sigmoid and diverging (2026-12-22 run: base falls 5/10 ->
    # 10/10, cost 0.95 -> 2.64 in 2 gens). Cap per-gen delta norm.
    raw_norm = float(np.linalg.norm(delta))
    capped = raw_norm > max_delta_norm > 0
    if capped:
        delta = delta * (max_delta_norm / raw_norm)
    return theta + delta, {"kept": order.tolist(),
                           "cost_std": float(std),
                           "grad_norm": float(np.linalg.norm(grad)),
                           "delta_norm": float(np.linalg.norm(delta)),
                           "delta_raw_norm": raw_norm,
                           "delta_capped": bool(capped),
                           "skipped": False}


def self_test() -> None:
    # Zero residual -> neutral synergy; alpha bounds the deviation.
    raw = np.array([0.0, 10.0, -10.0])
    syn = 0.5 + ALPHA * (1 / (1 + np.exp(-raw)) - 0.5)
    assert syn[0] == 0.5 and abs(syn[1] - 0.65) < 1e-3
    assert abs(syn[2] - 0.35) < 1e-3
    # Cost ordering: fall worse than survive, tilt worse, residual taxed.
    t_low = np.full(100, 0.05)
    t_high = np.full(100, 0.3)
    assert trial_cost(True, t_low, 50, 100, 0.0) > \
        trial_cost(False, t_low, 100, 100, 0.0)
    assert trial_cost(False, t_high, 100, 100, 0.0) > \
        trial_cost(False, t_low, 100, 100, 0.0)
    assert trial_cost(False, t_low, 100, 100, 0.01) > \
        trial_cost(False, t_low, 100, 100, 0.0)
    # ARS: cost decreasing along +eps direction moves theta that way.
    rng = np.random.default_rng(0)
    theta = np.zeros((2, 3))
    eps = [rng.standard_normal((2, 3)) for _ in range(4)]
    # cost(theta) = -sum(theta) -> plus cheaper when eps sum positive.
    cp = [float(-(0.1 * e).sum()) for e in eps]
    cm = [float((0.1 * e).sum()) for e in eps]
    new, info = ars_update(theta, eps, cp, cm, sigma=0.1, step=0.02,
                           top_b=4)
    assert new.sum() > 0 and not info["skipped"]
    # Trust region caps an oversized delta norm exactly.
    big, info_big = ars_update(theta, eps, cp, cm, sigma=0.1,
                               step=100.0, top_b=4, max_delta_norm=0.5)
    assert abs(np.linalg.norm(big - theta) - 0.5) < 1e-9
    assert info_big["delta_capped"] and info_big["delta_raw_norm"] > 0.5
    # Degenerate costs -> no update.
    new2, info2 = ars_update(theta, eps, [1.0] * 4, [1.0] * 4,
                             sigma=0.1, step=0.02, top_b=4)
    assert np.allclose(new2, theta) and info2["skipped"]
    # v4 broad distribution: deterministic, audit seeds untouched.
    sc1, w1, g1 = broad_scenarios(3)
    sc2, w2, g2 = broad_scenarios(3)
    assert sc1 == sc2 and len(sc1) == 26 and g1.sum() == 10
    assert all(sc["seed"] < 200 for sc in sc1)
    assert len({sc["seed"] for sc in sc1 if sc["seed"] < 140}) == 4
    sc5, w5, g5 = broad_v5_scenarios(3)
    assert sc5 == broad_v5_scenarios(3)[0] and len(sc5) == 34
    assert g5.sum() == 18 and all(sc["seed"] < 200 for sc in sc5)
    # Theta projection caps norm and decays.
    big = np.ones((8, 129))
    proj = project_theta(big, norm_cap=1.2, weight_decay=0.01)
    assert abs(np.linalg.norm(proj) - 1.2) < 1e-9
    print("self-test OK")


# ------------------------------------------------------------ rollouts
class Evaluator:
    def __init__(self, ckpt_path=CKPT, batch=16, alpha=ALPHA):
        self.alpha = alpha
        import torch
        from robot_control.model import CerebellarControlModel
        torch.set_num_threads(2)
        ckpt = torch.load(ROOT / ckpt_path, map_location="cpu",
                          weights_only=False)
        self.norm = {k: np.asarray(v, dtype=np.float64)
                     for k, v in ckpt["normalizer"].items()}
        self.model = CerebellarControlModel(ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.state_dim = self.model.state_dim
        self.batch = batch
        self.ticks_total = 0
        self.wall_total = 0.0

    def evaluate(self, thetas, scenarios, alphas=None):
        """thetas: list of (8, state_dim+1); scenarios: list of
        (direction, force_n, seed). Returns costs array
        (len(thetas), len(scenarios)) and per-trial dicts."""
        import torch
        from sim.g1_sim import G1Sim
        from sim.spinal_balance import SpinalBalance

        jobs = [(ti, si) for ti in range(len(thetas))
                for si in range(len(scenarios))]
        costs = np.zeros((len(thetas), len(scenarios)))
        details = {}
        max_ticks = int(TRIAL_S / DT)
        t0 = time.time()
        for start in range(0, len(jobs), self.batch):
            chunk = jobs[start:start + self.batch]
            B = len(chunk)
            sims, balances, obs_list = [], [], []
            for ti, si in chunk:
                sc = norm_scenario(scenarios[si])
                sim = G1Sim(seed=sc["seed"], max_steps=max_ticks)
                apply_dr(sim, sc)
                sim.target_vx = 0.0
                sims.append(sim)
                balances.append(SpinalBalance())
                obs_list.append(sim.reset())
            theta_t = torch.from_numpy(np.stack(
                [thetas[ti] for ti, _ in chunk]).astype(np.float32))
            alpha_t = torch.tensor(
                [[(alphas[ti] if alphas is not None else self.alpha)]
                 for ti, _ in chunk], dtype=torch.float32)
            prev_com = [s.data.subtree_com[s._pelvis_id][:2].copy()
                        for s in sims]
            tilt_hist = [[] for _ in range(B)]
            resid_sq = np.zeros(B)
            alive = np.ones(B, dtype=bool)
            fallen = np.zeros(B, dtype=bool)
            ticks_alive = np.full(B, max_ticks)
            hidden = None
            obs_mean, obs_std = self.norm["obs_mean"], self.norm["obs_std"]
            with torch.no_grad():
                for t in range(max_ticks):
                    if not alive.any():
                        break
                    obs_arr = np.stack(obs_list)
                    x = np.clip((obs_arr - obs_mean) / obs_std, -10, 10)
                    xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(1)
                    state, hidden = self.model.trunk_state(xt, hidden)
                    s = state[:, 0, :]                       # (B,128)
                    aug = torch.cat([s, torch.ones(B, 1)], dim=1)
                    raw = torch.einsum("bij,bj->bi", theta_t, aug)
                    syn = 0.5 + alpha_t * (torch.sigmoid(raw) - 0.5)
                    syn_np = syn.numpy().astype(np.float32)
                    ts = t * DT
                    for b in range(B):
                        if not alive[b]:
                            continue
                        ti, si = chunk[b]
                        sc = norm_scenario(scenarios[si])
                        direction, force = sc["direction"], sc["force_n"]
                        dx, dy = DIRECTIONS[direction]
                        sim = sims[b]
                        if sc["push_start_s"] <= ts < sc["push_start_s"] + \
                                PUSH_DURATION_S:
                            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = \
                                [force * dx, force * dy, 0.0]
                        else:
                            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
                        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
                        com_vel = (com - prev_com[b]) / DT
                        prev_com[b] = com
                        offsets = balances[b].offsets(com, com_vel)
                        act = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8
                                       + [0.0] * 3, dtype=np.float32)
                        act[0:8] = syn_np[b]
                        resid_sq[b] += float(np.mean(
                            (syn_np[b] - 0.5) ** 2))
                        obs, _r, done, info = sim.step(
                            act, extra_q_offset=offsets, cpg_scale=0.0)
                        obs_list[b] = obs
                        tilt_hist[b].append(max(abs(float(obs[36])),
                                                abs(float(obs[37]))))
                        self.ticks_total += 1
                        if info["fallen"]:
                            fallen[b] = True
                            alive[b] = False
                            ticks_alive[b] = t + 1
                        elif done:
                            alive[b] = False
            for b, (ti, si) in enumerate(chunk):
                tilt = np.array(tilt_hist[b])
                n = max(len(tilt), 1)
                c = trial_cost(bool(fallen[b]), tilt,
                               int(ticks_alive[b]), max_ticks,
                               resid_sq[b] / n)
                costs[ti, si] = c
                sc = norm_scenario(scenarios[si])
                details[(ti, si)] = {
                    "direction": sc["direction"],
                    "force_n": sc["force_n"],
                    "seed": sc["seed"], "fallen": bool(fallen[b]),
                    "max_tilt_rad": round(float(tilt.max()), 4)
                    if len(tilt) else None,
                    "ticks_alive": int(ticks_alive[b]),
                    "cost": round(float(c), 4)}
        self.wall_total += time.time() - t0
        return costs, details

    def rate(self):
        return self.ticks_total / max(self.wall_total, 1e-9)


def scenario_set(seeds, frontier=True, guard=True):
    out = []
    if frontier:
        out += [(d, f, s) for (d, f) in FRONTIER for s in seeds]
    if guard:
        out += [(d, f, seeds[0]) for (d, f) in GUARD]
    return out



def norm_scenario(sc):
    """Tuple (direction, force, seed) or dict with DR fields."""
    if isinstance(sc, dict):
        return {"push_start_s": PUSH_START_S, **sc}
    d, f, seed = sc
    return {"direction": d, "force_n": float(f), "seed": int(seed),
            "push_start_s": PUSH_START_S}


def apply_dr(sim, sc):
    """Mild domain randomisation, deterministic per scenario dict.
    Paired candidates share identical scenario dicts, so DR never
    confounds antithetic differences."""
    if "friction_scale" not in sc:
        return
    m = sim.model
    m.geom_friction[:, 0] *= sc["friction_scale"]
    m.body_mass[:] *= sc["mass_scale"]
    m.body_inertia[:] *= sc["mass_scale"]
    m.dof_damping[:] *= sc["damping_scale"]
    sim._mj.mj_forward(m, sim.data)


def broad_scenarios(gen):
    """v4 training distribution: frontier 4 dirs x 4 rotating init
    seeds (pool 100-131) + guard 5 x 2 rotating seeds (140-155),
    each with deterministic mild DR. Returns (scenarios, weights,
    is_guard). Audit seeds (>=200) never appear here."""
    frontier_seeds = [100 + (gen * 4 + i) % 32 for i in range(4)]
    guard_seeds = [140 + (gen * 2 + i) % 16 for i in range(2)]
    scenarios, weights, is_guard = [], [], []
    cells = ([(d, f, s, False) for (d, f) in FRONTIER
              for s in frontier_seeds]
             + [(d, f, s, True) for (d, f) in GUARD
                for s in guard_seeds])
    for idx, (d, f, seed, guard) in enumerate(cells):
        rng = np.random.default_rng(seed * 100003 + gen * 101 + idx)
        scenarios.append({
            "direction": d, "seed": int(seed),
            "force_n": float(f * rng.uniform(0.9, 1.1)) if f else 0.0,
            "push_start_s": float(rng.uniform(0.8, 1.2)),
            "friction_scale": float(rng.uniform(0.8, 1.2)),
            "mass_scale": float(rng.uniform(0.95, 1.05)),
            "damping_scale": float(rng.uniform(0.9, 1.1))})
        weights.append(0.5 if guard else 1.0)
        is_guard.append(guard)
    return scenarios, np.array(weights), np.array(is_guard)


CANARY = [("+x", 25.0), ("-x", 25.0), ("+y", 25.0), ("-y", 25.0)]


def broad_v5_scenarios(gen):
    """v5 anti-catastrophe distribution (2026-12-23 diagnosis):
    frontier 4x4 rotating seeds 100-131 + guard 5x2 seeds 140-155
    (weight 1.0) + low-force canary 4 dirs x25N x2 seeds 160-175
    (guard-class: v4 bad flips occurred even at 25N on seed 313).
    Audit seeds >=340 never appear here."""
    frontier_seeds = [100 + (gen * 4 + i) % 32 for i in range(4)]
    guard_seeds = [140 + (gen * 2 + i) % 16 for i in range(2)]
    canary_seeds = [160 + (gen * 2 + i) % 16 for i in range(2)]
    scenarios, weights, is_guard = [], [], []
    cells = ([(d, f, s, False) for (d, f) in FRONTIER
              for s in frontier_seeds]
             + [(d, f, s, True) for (d, f) in GUARD
                for s in guard_seeds]
             + [(d, f, s, True) for (d, f) in CANARY
                for s in canary_seeds])
    for idx, (d, f, seed, guard) in enumerate(cells):
        rng = np.random.default_rng(seed * 100003 + gen * 101 + idx)
        scenarios.append({
            "direction": d, "seed": int(seed),
            "force_n": float(f * rng.uniform(0.9, 1.1)) if f else 0.0,
            "push_start_s": float(rng.uniform(0.8, 1.2)),
            "friction_scale": float(rng.uniform(0.8, 1.2)),
            "mass_scale": float(rng.uniform(0.95, 1.05)),
            "damping_scale": float(rng.uniform(0.9, 1.1))})
        weights.append(1.0)
        is_guard.append(guard)
    return scenarios, np.array(weights), np.array(is_guard)


def project_theta(theta, norm_cap, weight_decay):
    theta = theta * (1.0 - weight_decay)
    n = float(np.linalg.norm(theta))
    if norm_cap > 0 and n > norm_cap:
        theta = theta * (norm_cap / n)
    return theta

# --------------------------------------------------------------- modes
def pilot(args):
    ev = Evaluator(batch=args.batch, alpha=args.alpha)
    rng = np.random.default_rng(12345)
    if getattr(args, "broad_v5", False):
        scenarios, _w, _g = broad_v5_scenarios(0)
    elif args.broad:
        scenarios, _w, _g = broad_scenarios(0)
    else:
        scenarios = scenario_set(seeds=[0, 1], guard=False)
    zero = np.zeros((8, ev.state_dim + 1))
    thetas = [zero, zero.copy()]  # duplicate: determinism check
    labels = ["zero", "zero_dup"]
    sigmas = (0.03,) if getattr(args,"broad_v5",False) else ((0.04,) if args.broad else (0.05, 0.1))
    n_dir = 2 if (args.broad or getattr(args,"broad_v5",False)) else 4
    for sigma in sigmas:
        for i in range(n_dir):
            eps = rng.standard_normal(zero.shape)
            thetas.append(sigma * eps)
            labels.append(f"s{sigma}_p{i}")
            thetas.append(-sigma * eps)
            labels.append(f"s{sigma}_m{i}")
    t0 = time.time()
    costs, details = ev.evaluate(thetas, scenarios)
    wall = time.time() - t0
    print(f"rollouts {len(thetas)}x{len(scenarios)}="
          f"{len(thetas)*len(scenarios)} wall {wall:.1f}s "
          f"aggregate {ev.rate():.0f} ticks/s batch={args.batch}")
    base = costs[0]
    print(f"zero baseline mean cost {base.mean():.4f} "
          f"falls {sum(details[(0,si)]['fallen'] for si in range(len(scenarios)))}/{len(scenarios)}")
    print(f"determinism max|zero-zero_dup| = "
          f"{np.abs(costs[0]-costs[1]).max():.2e}")
    for sigma in sigmas:
        diffs, means = [], []
        for i in range(n_dir):
            p = labels.index(f"s{sigma}_p{i}")
            m = labels.index(f"s{sigma}_m{i}")
            diffs.append(costs[p].mean() - costs[m].mean())
            means += [costs[p].mean(), costs[m].mean()]
        print(f"sigma {sigma}: antithetic mean-cost diffs "
              f"{[round(d,4) for d in diffs]} "
              f"candidate mean costs {[round(x,4) for x in means]}")
    for si, sc in enumerate(scenarios):
        d = details[(0, si)]
        print(f"  base {sc}: fall={d['fallen']} tilt={d['max_tilt_rad']} "
              f"ticks={d['ticks_alive']} cost={d['cost']}")
    out = {"wall_s": wall, "ticks_per_s": ev.rate(), "batch": args.batch,
           "labels": labels, "mean_costs": costs.mean(axis=1).tolist(),
           "scenarios": [str(s) for s in scenarios],
           "base_details": [details[(0, si)]
                            for si in range(len(scenarios))]}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


def train(args):
    ev = Evaluator(batch=args.batch, alpha=args.alpha)
    state_path = Path(args.out + ".state.npz")
    log_path = Path(args.out + ".jsonl")
    if state_path.exists():
        st = np.load(state_path)
        theta, gen = st["theta"], int(st["gen"])
        print(f"resuming gen {gen} theta_norm {np.linalg.norm(theta):.4f}",
              flush=True)
    else:
        theta = np.zeros((8, ev.state_dim + 1))
        if getattr(args, "init_theta_file", ""):
            theta = np.load(args.init_theta_file)["theta"].astype(np.float64)
            if args.init_theta_norm > 0:
                theta = theta * (args.init_theta_norm
                                 / np.linalg.norm(theta))
            print(f"init theta from {args.init_theta_file} "
                  f"norm {np.linalg.norm(theta):.4f}", flush=True)
        gen = 0
    n_gens = args.gens
    if args.target_gen > 0:
        n_gens = max(0, args.target_gen - gen)
    for g in range(gen, gen + n_gens):
        rng = np.random.default_rng(1000 + g)
        if getattr(args, "broad_v5", False):
            scenarios, weights, is_guard = broad_v5_scenarios(g)
            seeds = sorted({sc["seed"] for sc in scenarios})
        elif args.broad:
            scenarios, weights, is_guard = broad_scenarios(g)
            seeds = sorted({sc["seed"] for sc in scenarios})
        else:
            seeds = [g % 5, (g + 1) % 5]
            scenarios = scenario_set(seeds=seeds, guard=False) + \
                [(GUARD[g % 4][0], GUARD[g % 4][1], 0),
                 ("stand", 0.0, 0)]
            weights = np.ones(len(scenarios))
            is_guard = np.zeros(len(scenarios), dtype=bool)
        eps_list = [rng.standard_normal(theta.shape)
                    for _ in range(args.pairs)]
        thetas = [theta]
        for eps in eps_list:
            thetas.append(theta + args.sigma * eps)
            thetas.append(theta - args.sigma * eps)
        print(f"gen {g} start seeds={seeds} candidates={len(thetas)} "
              f"scenarios={len(scenarios)}", flush=True)
        t0 = time.time()
        costs, details = ev.evaluate(thetas, scenarios)
        wall = time.time() - t0
        # Fitness: weighted mean cost + strong guard-fall penalty.
        guard_falls = np.array([
            np.mean([details[(ti, si)]["fallen"]
                     for si in range(len(scenarios)) if is_guard[si]])
            if is_guard.any() else 0.0
            for ti in range(len(thetas))])
        mean_costs = (costs @ weights) / weights.sum() \
            + args.guard_fall_penalty * guard_falls
        if getattr(args, "worst_k_penalty", 0.0) > 0:
            k = min(args.worst_k, costs.shape[1])
            worst = np.sort(costs, axis=1)[:, -k:].mean(axis=1)
            mean_costs = mean_costs + args.worst_k_penalty * worst
        cp = [mean_costs[1 + 2 * i] for i in range(args.pairs)]
        cm = [mean_costs[2 + 2 * i] for i in range(args.pairs)]
        theta_new, info = ars_update(theta, eps_list, cp, cm,
                                     args.sigma, args.step, args.top_b,
                                     max_delta_norm=args.max_delta_norm)
        falls_base = sum(details[(0, si)]["fallen"]
                         for si in range(len(scenarios)))
        rec = {"gen": g, "alpha": args.alpha, "seeds": seeds, "wall_s": round(wall, 1),
               "ticks_per_s": round(ev.rate()),
               "base_cost": round(float(mean_costs[0]), 4),
               "base_falls": f"{falls_base}/{len(scenarios)}",
               "best_cand_cost": round(float(mean_costs[1:].min()), 4),
               "cand_cost_std": round(float(mean_costs[1:].std()), 4),
               "theta_norm": round(float(np.linalg.norm(theta)), 4),
               "base_guard_fall_rate": round(float(guard_falls[0]), 4),
               **{k: (round(v, 5) if isinstance(v, float) else v)
                  for k, v in info.items()}}
        theta = project_theta(theta_new, args.theta_norm_cap,
                              args.weight_decay)
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        tmp = state_path.with_suffix(".tmp.npz")
        np.savez(tmp, theta=theta, gen=g + 1)
        with open(tmp, "rb") as fh:
            import os; os.fsync(fh.fileno())
        if state_path.exists():
            import shutil; shutil.copyfile(
                state_path, str(state_path) + ".bak")
        tmp.replace(state_path)
        print(json.dumps(rec), flush=True)
    print("RESIDUAL_ES_TRAIN_DONE")


def evaluate_grid(args):
    ev = Evaluator(batch=args.batch, alpha=args.alpha)
    if args.theta_file and Path(args.theta_file).exists():
        theta = np.load(args.theta_file)["theta"]
    else:
        theta = np.zeros((8, ev.state_dim + 1))
    seeds = ([int(x) for x in args.seeds.split(",") if x.strip()]
             if args.seeds else None)
    if args.grid == "oracle60":
        scenarios = [(d, f, s) for d in ("+x", "-x", "+y", "-y")
                     for f in (25.0, 50.0, 75.0, 100.0, 150.0)
                     for s in (seeds or (0, 1, 2))]
    else:  # frontier held-out seeds
        fs = seeds or (10, 11, 12)
        guard_seeds = fs if args.guard_all_seeds else fs[:1]
        scenarios = [(d, f, s) for (d, f) in FRONTIER
                     for s in fs] + \
                    [(d, f, s) for (d, f) in GUARD
                     for s in guard_seeds]
    zero = np.zeros_like(theta)
    # Variants: zero residual, theta at the training alpha 0.3 (only
    # when evaluating a different alpha, for a paired alpha comparison
    # on identical scenarios), theta at args.alpha. With --theta-file-b,
    # variants are base / theta@alpha / theta_b@alpha_b (two distinct
    # thetas, e.g. incumbent vs candidate on fresh seeds).
    variants = [("base", zero, args.alpha)]
    theta_b = None
    if args.theta_file_b:
        theta_b = np.load(args.theta_file_b)["theta"]
        variants.append(("theta", theta, args.alpha))
        variants.append(("theta_b", theta_b, args.alpha_b))
    else:
        if abs(args.alpha - ALPHA) > 1e-9:
            variants.append(("theta_alpha03", theta, ALPHA))
        variants.append(("theta", theta, args.alpha))
    costs, details = ev.evaluate([v[1] for v in variants], scenarios,
                                 alphas=[v[2] for v in variants])
    rows = []
    for si, sc in enumerate(scenarios):
        row = {"scenario": list(sc)}
        for vi, (name, _th, _al) in enumerate(variants):
            row[name] = details[(vi, si)]
        rows.append(row)
    def flips(ref, cand):
        good = sum(1 for r in rows
                   if r[ref]["fallen"] and not r[cand]["fallen"])
        bad = sum(1 for r in rows
                  if r[cand]["fallen"] and not r[ref]["fallen"])
        return good, bad
    flips_good, flips_bad = flips("base", "theta")
    vidx = {name: i for i, (name, _t, _a) in enumerate(variants)}
    summary = {
        "grid": args.grid, "n": len(scenarios), "alpha": args.alpha,
        "seeds": seeds,
        "theta_file": args.theta_file,
        "theta_norm": float(np.linalg.norm(theta)),
        "base_falls": sum(r["base"]["fallen"] for r in rows),
        "theta_falls": sum(r["theta"]["fallen"] for r in rows),
        "flips_good": flips_good, "flips_bad": flips_bad,
        "base_mean_cost": float(costs[vidx["base"]].mean()),
        "theta_mean_cost": float(costs[vidx["theta"]].mean()),
        "base_tilt_median": float(np.median(
            [r["base"]["max_tilt_rad"] for r in rows])),
        "theta_tilt_median": float(np.median(
            [r["theta"]["max_tilt_rad"] for r in rows])),
        "ticks_per_s": ev.rate()}
    if theta_b is not None:
        gb, bb = flips("base", "theta_b")
        gt, bt = flips("theta", "theta_b")
        summary.update({
            "theta_b_file": args.theta_file_b,
            "alpha_b": args.alpha_b,
            "theta_b_norm": float(np.linalg.norm(theta_b)),
            "theta_b_falls": sum(r["theta_b"]["fallen"] for r in rows),
            "theta_b_mean_cost": float(costs[vidx["theta_b"]].mean()),
            "theta_b_tilt_median": float(np.median(
                [r["theta_b"]["max_tilt_rad"] for r in rows])),
            "theta_b_flips_good_vs_base": gb,
            "theta_b_flips_bad_vs_base": bb,
            "theta_b_flips_good_vs_theta": gt,
            "theta_b_flips_bad_vs_theta": bt})
    elif len(variants) == 3:
        g03, b03 = flips("theta_alpha03", "theta")
        summary.update({
            "theta_alpha03_falls": sum(
                r["theta_alpha03"]["fallen"] for r in rows),
            "theta_alpha03_mean_cost": float(costs[1].mean()),
            "theta_alpha03_tilt_median": float(np.median(
                [r["theta_alpha03"]["max_tilt_rad"] for r in rows])),
            "flips_good_vs_alpha03": g03,
            "flips_bad_vs_alpha03": b03})
    Path(args.out + ".json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--grid", default="frontier",
                    choices=["frontier", "oracle60"])
    ap.add_argument("--theta-file", default="")
    ap.add_argument("--theta-file-b", default="",
                    help="second theta for paired incumbent-vs-"
                         "candidate eval (variant theta_b)")
    ap.add_argument("--alpha-b", type=float, default=ALPHA)
    ap.add_argument("--seeds", default="",
                    help="comma-separated eval seeds overriding grid "
                         "defaults (fresh-seed confirmation)")
    ap.add_argument("--guard-all-seeds", action="store_true",
                    help="frontier grid: run guard scenarios on every "
                         "seed instead of only the first")
    ap.add_argument("--out", default="data/residual_es_pilot.json")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gens", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--top-b", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--max-delta-norm", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--broad", action="store_true",
                    help="v4 broad-seed + DR training distribution")
    ap.add_argument("--broad-v5", action="store_true",
                    help="v5 anti-catastrophe distribution")
    ap.add_argument("--init-theta-file", default="")
    ap.add_argument("--init-theta-norm", type=float, default=0.0)
    ap.add_argument("--worst-k", type=int, default=4)
    ap.add_argument("--worst-k-penalty", type=float, default=0.0)
    ap.add_argument("--theta-norm-cap", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--guard-fall-penalty", type=float, default=0.0)
    ap.add_argument("--target-gen", type=int, default=0,
                    help="if >0, train until state gen reaches this "
                         "(idempotent relaunch)")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.pilot:
        pilot(args)
    elif args.train:
        train(args)
    elif args.eval:
        evaluate_grid(args)
    else:
        ap.error("choose a mode")


if __name__ == "__main__":
    main()
