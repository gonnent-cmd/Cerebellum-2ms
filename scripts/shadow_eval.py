"""Shadow-mode alpha evaluation (closed-loop plan step 1, 2026-12-18).

The model only predicts; it never outputs force (alpha_cap = 0 by
construction -- the issued action is always the spinal baseline).
The spinal balance controller alone stands / recovers the G1 under
torso pushes, exactly as in the phase-3 push data collection
(scripts/collect_phase3_push.py): neutral synergy action, spinal
offsets passed as extra_q_offset (NOT part of the 27-dim action the
forward head is conditioned on), CPG off, target_vx = 0. Replicating
that interface matters: the forward head was trained on actions that
exclude the spinal offsets, so feeding it anything else would score
an interface mismatch, not body understanding.

Per tick we record the forward prediction error (previous tick's
prediction vs the state observed now), split contact (Fz/CoP, dims
33:39) vs non-contact (0:33), and alpha = exp(-err / err_scale) for
both. Primary criterion is the pre-registered one from
data/closed_loop_shadow_eval_plan.md, literal per-tick alpha with
err_scale = 1.476:

  * detection latency: push start -> alpha_noncontact < 0.5, target
    < 50 ms (note alpha < 0.5 needs err > 1.476 * ln 2 = 1.023,
    roughly 3x the median per-window non-contact RMSE ~0.35, so the
    literal criterion may simply never fire -- that is a result,
    not a bug);
  * false alarms: alpha_noncontact < 0.5 crossings during 60 s of
    undisturbed standing (after 1 s hidden-state burn-in), target 0;
  * discrimination: alpha valley for out-of-envelope pushes should
    be well below in-envelope valleys.

Because the literal per-tick criterion may be unreachable, the same
traces also yield diagnostic variants (alpha from a 50 ms rolling
RMSE, alpha_all including contact, alpha valley / min rolling err)
so a failed primary criterion can be attributed -- threshold too
strict vs signal absent -- without moving the goalposts after the
fact. Variants never replace the primary verdict.

Fair comparison: run the SAME scenarios/seeds for each checkpoint
with the SAME err_scale (default 1.476). Each checkpoint's own
suggested err_scale (from its grouped eval) can be passed as
--err-scale for a secondary run. Errors are scored in each
checkpoint's own normaliser scale (from the checkpoint, never
refit); both v3 checkpoints share the v3 normaliser, and the script
reports the normaliser checksum so a mismatch is visible.

Restart safety: every finished trial is appended to
<out>.trials.jsonl and skipped on rerun with the same arguments, so
a VM restart loses at most the trial in flight.

CPU guard: refuses to run while a training process is alive unless
--force is given (serial principle: never steal the training core).

Usage (only after training finishes):
  .venv-torch/bin/python scripts/shadow_eval.py \
      --ckpt checkpoints/g1_mid_stage3_v3_best.pt \
      --out data/shadow_5p7m
  .venv-torch/bin/python scripts/shadow_eval.py \
      --ckpt checkpoints/g1_mid12_stage3_v3_lr5.pt \
      --out data/shadow_12p8m_lr5
  python3 scripts/shadow_eval.py --self-test   # numpy-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DT = 0.002
PUSH_START_S = 1.0
PUSH_DURATION_S = 0.2
TRIAL_S = 6.0
STAND_S = 60.0
BURN_IN_S = 1.0
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0),
              "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
DEFAULT_FORCES = [25.0, 50.0, 75.0, 100.0, 150.0]
# Stage 2 spinal-balance envelope (0.2 s push): +x 75 / -x 50 /
# +y 75 / -y 150 N. In-envelope = at or below, out = above.
ENVELOPE = {"+x": 75.0, "-x": 50.0, "+y": 75.0, "-y": 150.0}
# Forward-target layout: q 0:12, qdot 12:24, rpy 24:27,
# ang_vel 27:30, lin_vel 30:33, Fz 33:35, CoP 35:39.
NONCONTACT = np.arange(0, 33)
CONTACT = np.arange(33, 39)
OBS_IDX_FOR_FORWARD = (
    list(range(0, 24)) + [36, 37, 38, 42, 43, 44, 39, 40, 41,
                           48, 49, 52, 53, 54, 55])
assert len(OBS_IDX_FOR_FORWARD) == 39
NEUTRAL_ACTION = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8
                          + [0.0, 0.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------- math
def alpha_from_err(err, err_scale):
    return np.exp(-np.asarray(err, dtype=np.float64) / err_scale)


def rolling_rmse(sq_err_per_tick, window):
    """Rolling RMSE over `window` ticks from per-tick mean sq error.

    Output[i] covers ticks i-window+1..i; the first window-1 entries
    use the ticks available so far (burn-in is excluded by callers).
    """
    sq = np.asarray(sq_err_per_tick, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(sq)])
    idx = np.arange(len(sq))
    lo = np.maximum(idx - window + 1, 0)
    return np.sqrt((c[idx + 1] - c[lo]) / (idx + 1 - lo))


def first_crossing_ms(alpha, start_tick, threshold=0.5):
    """Ms from start_tick until alpha first drops below threshold.

    None if it never does. Tick i is the error of the prediction made
    at tick i-1, observed at tick i; latency counts whole ticks.
    """
    below = np.flatnonzero(np.asarray(alpha)[start_tick:] < threshold)
    if len(below) == 0:
        return None
    return float(below[0] * DT * 1000.0)


def count_crossings(alpha, start_tick, threshold=0.5):
    """Number of downward threshold crossings at/after start_tick."""
    a = np.asarray(alpha)
    below = a < threshold
    starts = below.copy()
    starts[1:] = below[1:] & ~below[:-1]
    return int(starts[start_tick:].sum())


def summarise_trial(err_nc, err_all, err_contact, tilt, fallen,
                    err_scale, push_tick=None):
    """err_* are per-tick RMSE arrays aligned with observed ticks.

    Index 0 has no prediction (NaN) and is ignored by nan-aware ops.
    """
    alpha_nc = alpha_from_err(err_nc, err_scale)
    alpha_all = alpha_from_err(err_all, err_scale)
    roll_nc = rolling_rmse(np.nan_to_num(err_nc) ** 2, int(0.050 / DT))
    alpha_roll = alpha_from_err(roll_nc, err_scale)
    out = {
        "fallen": bool(fallen),
        "max_tilt_rad": float(np.nanmax(tilt)) if len(tilt) else None,
        "alpha_nc_min": float(np.nanmin(alpha_nc)),
        "alpha_all_min": float(np.nanmin(alpha_all)),
        "alpha_roll50ms_min": float(np.nanmin(alpha_roll)),
        "err_nc_median": float(np.nanmedian(err_nc)),
        "err_nc_p99": float(np.nanpercentile(err_nc, 99)),
        "err_contact_median": float(np.nanmedian(err_contact)),
    }
    if push_tick is not None:
        out["detect_ms_alpha_nc"] = first_crossing_ms(alpha_nc, push_tick)
        out["detect_ms_alpha_roll50ms"] = first_crossing_ms(
            alpha_roll, push_tick)
        # Valley during push + 0.5 s recovery window.
        end = min(len(alpha_nc), push_tick + int(0.7 / DT))
        out["alpha_nc_valley_push_window"] = float(
            np.nanmin(alpha_nc[push_tick:end]))
        out["alpha_roll50ms_valley_push_window"] = float(
            np.nanmin(alpha_roll[push_tick:end]))
    else:
        burn = int(BURN_IN_S / DT)
        out["false_alarms_alpha_nc"] = count_crossings(alpha_nc, burn)
        out["false_alarms_alpha_roll50ms"] = count_crossings(
            alpha_roll, burn)
        out["alpha_nc_min_after_burnin"] = float(np.nanmin(alpha_nc[burn:]))
    return out


def self_test() -> None:
    # alpha threshold arithmetic: alpha<0.5 iff err > scale*ln2.
    assert abs(alpha_from_err(1.476 * math.log(2), 1.476) - 0.5) < 1e-12
    # Rolling RMSE of a constant error is that error.
    r = rolling_rmse(np.full(100, 0.35 ** 2), 25)
    assert np.allclose(r[24:], 0.35)
    # Latency: alpha dips below 0.5 exactly 10 ticks after push tick.
    a = np.full(1000, 0.9)
    a[510:] = 0.4
    assert first_crossing_ms(a, 500) == 20.0
    assert first_crossing_ms(np.full(500, 0.9), 0) is None
    # Crossings count episodes, not ticks below threshold.
    a = np.array([0.9, 0.4, 0.4, 0.9, 0.3, 0.9])
    assert count_crossings(a, 0) == 2
    assert count_crossings(a, 3) == 1
    # Summary: quiet standing -> no false alarms, alpha near exp(-.35/1.476).
    n = int(STAND_S / DT)
    s = summarise_trial(np.full(n, 0.35), np.full(n, 0.4),
                        np.full(n, 0.6), np.full(n, 0.02), False, 1.476)
    assert s["false_alarms_alpha_nc"] == 0
    assert abs(s["alpha_nc_min"] - math.exp(-0.35 / 1.476)) < 1e-9
    # Push summary: error spike 25 ticks after push -> 50 ms latency.
    err = np.full(3000, 0.35)
    err[525:600] = 1.5
    s = summarise_trial(err, err, err, np.full(3000, 0.1), False,
                        1.476, push_tick=500)
    assert s["detect_ms_alpha_nc"] == 50.0
    assert s["alpha_nc_valley_push_window"] < 0.5
    print("self-test OK")


# ----------------------------------------------------------------- run
def training_alive() -> bool:
    try:
        out = subprocess.run(["pgrep", "-af", "robot_control.train"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and bool(out.stdout.strip())
    except Exception:
        return False


def run_trial(model, norm, direction, force_n, seed, stand=False):
    """One shadow trial. Returns per-tick error arrays + outcome.

    direction/force_n ignored when stand=True (60 s undisturbed).
    """
    import torch
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance

    total_s = STAND_S if stand else TRIAL_S
    max_steps = int(total_s / DT)
    sim = G1Sim(seed=seed, max_steps=max_steps)
    sim.target_vx = 0.0
    balance = SpinalBalance()
    obs = sim.reset()
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    obs_mean, obs_std = norm["obs_mean"], norm["obs_std"]
    next_mean, next_std = norm["next_mean"], norm["next_std"]

    err_nc = np.full(max_steps, np.nan)
    err_all = np.full(max_steps, np.nan)
    err_contact = np.full(max_steps, np.nan)
    tilt = np.zeros(max_steps)
    hidden = None
    prev_pred = None
    fallen = False
    dx, dy = DIRECTIONS[direction] if direction else (0.0, 0.0)
    act = NEUTRAL_ACTION.copy()

    with torch.no_grad():
        for t in range(max_steps):
            # Score previous tick's prediction against the state now.
            if prev_pred is not None:
                cur = (obs[OBS_IDX_FOR_FORWARD] - next_mean) / next_std
                e2 = (prev_pred - cur) ** 2
                err_nc[t] = math.sqrt(float(e2[NONCONTACT].mean()))
                err_contact[t] = math.sqrt(float(e2[CONTACT].mean()))
                err_all[t] = math.sqrt(float(e2.mean()))
            tilt[t] = max(abs(float(obs[36])), abs(float(obs[37])))

            # Shadow prediction conditioned on the action about to be
            # issued (the spinal baseline; alpha_cap = 0).
            x = np.clip((obs - obs_mean) / obs_std, -10.0, 10.0)
            xt = torch.from_numpy(x.astype(np.float32)).view(1, 1, -1)
            state, hidden = model.trunk_state(xt, hidden)
            issued = torch.from_numpy(act).view(1, 1, -1)
            prev_pred = model.predict_forward(
                state, issued).numpy()[0, 0].astype(np.float64)

            ts = t * DT
            if (not stand and PUSH_START_S <= ts
                    < PUSH_START_S + PUSH_DURATION_S):
                sim.data.xfrc_applied[sim._pelvis_id, 0:3] = [
                    force_n * dx, force_n * dy, 0.0]
            else:
                sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
            com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
            com_vel = (com - prev_com) / DT
            prev_com = com
            offsets = balance.offsets(com, com_vel)
            obs, _r, done, info = sim.step(
                act, extra_q_offset=offsets, cpg_scale=0.0)
            if info["fallen"]:
                fallen = True
                err_nc, err_all, err_contact, tilt = (
                    a[:t + 1] for a in (err_nc, err_all, err_contact, tilt))
                break
            if done:
                break
    sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
    return err_nc, err_all, err_contact, tilt, fallen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out", help="output prefix (.json/.md/.trials.jsonl)")
    ap.add_argument("--err-scale", type=float, default=1.476)
    ap.add_argument("--forces", type=float, nargs="+",
                    default=DEFAULT_FORCES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-stand", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="run even while training is alive (steals CPU)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    assert args.ckpt and args.out, "--ckpt and --out required"
    if training_alive() and not args.force:
        print("REFUSING: training process is alive; shadow eval is "
              "serial after training (pass --force to override).")
        sys.exit(2)

    import torch
    from robot_control.model import CerebellarControlModel

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    norm = {k: np.asarray(v, dtype=np.float64)
            for k, v in ckpt["normalizer"].items()}
    norm_hash = hashlib.sha256(
        norm["obs_mean"].tobytes() + norm["next_std"].tobytes()
    ).hexdigest()[:12]
    model = CerebellarControlModel(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"ckpt {args.ckpt} epoch={ckpt.get('epoch')} "
          f"normaliser_hash={norm_hash} err_scale={args.err_scale}")

    trials_path = Path(args.out + ".trials.jsonl")
    done_keys = set()
    if trials_path.exists():
        for line in trials_path.read_text().splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["key"])
        print(f"resuming: {len(done_keys)} trials already done")

    plan = []
    if not args.skip_stand:
        plan.append(("stand", None, 0.0, args.seeds[0]))
    for direction in DIRECTIONS:
        for force in args.forces:
            for seed in args.seeds:
                plan.append(("push", direction, force, seed))

    results = []
    if trials_path.exists():
        results = [json.loads(l) for l in
                   trials_path.read_text().splitlines() if l.strip()]
    for kind, direction, force, seed in plan:
        key = f"{kind}|{direction}|{force}|{seed}|{args.err_scale}"
        if key in done_keys:
            continue
        err_nc, err_all, err_contact, tilt, fallen = run_trial(
            model, norm, direction, force, seed, stand=(kind == "stand"))
        push_tick = int(PUSH_START_S / DT) if kind == "push" else None
        rec = {"key": key, "kind": kind, "direction": direction,
               "force_n": force, "seed": seed,
               **summarise_trial(err_nc, err_all, err_contact, tilt,
                                  fallen, args.err_scale, push_tick)}
        if kind == "push":
            rec["in_envelope"] = force <= ENVELOPE[direction]
        with open(trials_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        results.append(rec)
        print(json.dumps(rec), flush=True)

    pushes = [r for r in results if r["kind"] == "push"]
    stand = next((r for r in results if r["kind"] == "stand"), None)
    detected = [r["detect_ms_alpha_nc"] for r in pushes
                if r["detect_ms_alpha_nc"] is not None]
    summary = {
        "ckpt": args.ckpt, "ckpt_epoch": ckpt.get("epoch"),
        "normaliser_hash": norm_hash, "err_scale": args.err_scale,
        "primary_criterion": {
            "stand_false_alarms": (stand or {}).get(
                "false_alarms_alpha_nc"),
            "push_trials": len(pushes),
            "push_detected_alpha_nc_below_0p5": len(detected),
            "detect_ms_median": (float(np.median(detected))
                                 if detected else None),
            "detect_ms_min": min(detected) if detected else None,
        },
        "alpha_valley_median_in_envelope": float(np.median([
            r["alpha_nc_valley_push_window"] for r in pushes
            if r["in_envelope"]])) if pushes else None,
        "alpha_valley_median_out_envelope": float(np.median([
            r["alpha_nc_valley_push_window"] for r in pushes
            if not r["in_envelope"]])) if pushes else None,
        "note": ("Primary verdict is the pre-registered per-tick "
                 "alpha_nc with this err_scale; roll50ms / alpha_all "
                 "fields are diagnostics only. Shadow mode: model "
                 "never issued force; spinal balance alone controlled "
                 "the body, interface identical to phase-3 push data."),
    }
    with open(args.out + ".json", "w") as f:
        json.dump({"summary": summary, "trials": results}, f, indent=2)
    lines = [f"# Shadow alpha eval: {args.ckpt}", "",
             f"err_scale {args.err_scale}, normaliser hash {norm_hash}",
             "", "```json", json.dumps(summary, indent=2), "```", "",
             summary["note"]]
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
