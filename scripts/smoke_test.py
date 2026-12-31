"""CPU smoke test: tiny config end-to-end in <2 minutes.

Steps:
  1. Load configs/tiny.yaml, build the model, count parameters (<1M).
  2. Generate mock data, fit normalisers, build a DataLoader.
  3. Run ONE training step (forward + inverse loss, backward, optimiser step).
  4. Forward pass shape check: (B, T, 89) -> forward (B, T, 39),
     inverse (B, T, 27); bounded inverse action within the ranges in
     model.INVERSE_SLICES.
  5. Single-tick real-time inference via RealTimeCerebellum: input
     validation, output bounds, alpha behaviour on a simulated timeout.
  6. Latency report (diagnostic only — the 2ms budget applies to the
     deployed quantised model on an onboard accelerator, not this VM).

Exit code 0 = PASS, 1 = FAIL. Prints a summary at the end.
Run from the project root:
  python -m scripts.smoke_test
  python -m scripts.smoke_test --config configs/full.yaml   # param count only, slow on CPU
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_control.data import ControlDataset, Normalizer, generate_mock_sequences
from robot_control.eval import measure_latency
from robot_control.inference import RealTimeCerebellum
from robot_control.model import CerebellarControlModel, bound_inverse_action, count_params
from robot_control.train import build_optimizers, load_config


def check(cond: bool, msg: str, failures: list):
    status = "OK  " if cond else "FAIL"
    print(f"[{status}] {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--param-count-only", action="store_true",
                    help="Only build the model and count parameters (for full.yaml on CPU).")
    args = ap.parse_args()
    failures: list = []
    t_start = time.time()

    cfg = load_config(args.config)
    print(f"== smoke test: {args.config} ==")
    model = CerebellarControlModel(cfg)
    n = count_params(model)
    print(f"parameters: total={n['total']:,} trainable={n['trainable']:,}")
    check(n["total"] < 1_000_000 if "tiny" in args.config else n["total"] > 50_000_000,
          f"parameter count in expected range ({n['total']:,})", failures)
    if args.param_count_only:
        print(f"PASS (param-count only) in {time.time()-t_start:.1f}s")
        return 0 if not failures else 1

    # --- mock data ---------------------------------------------------------
    obs, action, next_state = generate_mock_sequences(64, 16, seed=0)
    check(obs.shape[1] == 89 and action.shape[1] == 27 and next_state.shape[1] == 39,
          f"mock data shapes obs={obs.shape} action={action.shape} next={next_state.shape}", failures)
    norm_obs, norm_act, norm_next = (Normalizer.fit(obs), Normalizer.fit(action),
                                     Normalizer.fit(next_state))
    # Action targets stay physical; inverse loss scales by action std.
    ds = ControlDataset(norm_obs(obs), action, norm_next(next_state), 16)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    check(len(ds) > 0, f"dataset windows: {len(ds)}", failures)

    # --- one training step -------------------------------------------------
    optimizers = build_optimizers(model, cfg)
    model.train()
    ob, ac, ns = next(iter(loader))
    fwd, inv_raw, _ = model(ob)
    inv = bound_inverse_action(inv_raw)
    act_std = torch.from_numpy(norm_act.std)
    loss = F.mse_loss(fwd, ns) + F.mse_loss(inv / act_std, ac / act_std)
    check(torch.isfinite(loss), f"one training step loss finite: {float(loss.detach()):.6f}", failures)
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for opt in optimizers:
        opt.step()
    check(all(torch.isfinite(p).all() for p in model.parameters()),
          "parameters finite after one optimiser step", failures)

    # --- forward-pass shapes + output bounds --------------------------------
    check(fwd.shape == (8, 16, 39), f"forward head shape {tuple(fwd.shape)} == (8, 16, 39)", failures)
    check(inv.shape == (8, 16, 27), f"inverse head shape {tuple(inv.shape)} == (8, 16, 27)", failures)
    inv_np = inv.detach().numpy()
    check(bool((inv_np[:, :, 0:8] >= 0).all() and (inv_np[:, :, 0:8] <= 1).all()),
          "synergy activations in [0, 1]", failures)
    check(bool((inv_np[:, :, 8:16] >= 0.5).all() and (inv_np[:, :, 8:16] <= 2.0).all()),
          "stiffness in [0.5, 2.0]", failures)
    check(bool((inv_np[:, :, 16:24] >= 0.5).all() and (inv_np[:, :, 16:24] <= 2.0).all()),
          "damping in [0.5, 2.0]", failures)
    check(bool(np.abs(inv_np[:, :, 24:25]).max() <= 0.05 + 1e-6),
          f"CPG phase increment |.| <= 0.05 (max {np.abs(inv_np[:, :, 24:25]).max():.4f})", failures)
    check(bool(np.abs(inv_np[:, :, 25:27]).max() <= 0.10 + 1e-6),
          "foot-placement correction |.| <= 0.10 m", failures)

    # --- real-time inference stub -------------------------------------------
    rt = RealTimeCerebellum(model, normalizer_obs=norm_obs, normalizer_next=norm_next)
    baseline = np.zeros(27, dtype=np.float32)
    baseline[8:16] = 1.2
    baseline[16:24] = 1.0
    out = rt.step(obs[0], baseline)
    check(out["action"].shape == (27,), f"real-time step action shape {out['action'].shape}", failures)
    check(np.isfinite(out["action"]).all(), "real-time step action finite", failures)
    alpha_before = rt.alpha
    out_timeout = rt.step(obs[0], baseline, timed_out=True)
    check(out_timeout["alpha"] < alpha_before,
          f"alpha decays on timeout: {alpha_before:.3f} -> {out_timeout['alpha']:.3f}", failures)
    check(np.allclose(out_timeout["action"], baseline),
          "timeout returns the spinal baseline action", failures)

    # --- prediction-error health signal (soft fault) ------------------------
    # A fresh controller: first tick stores a prediction (error is NaN —
    # nothing to compare yet), second tick compares it with reality.
    rt2 = RealTimeCerebellum(model, normalizer_obs=norm_obs, normalizer_next=norm_next)
    o1 = rt2.step(obs[0], baseline)
    check(not np.isfinite(o1["prediction_error"]),
          "prediction error NaN on first tick (no previous prediction)", failures)
    o2 = rt2.step(obs[1], baseline)
    check(np.isfinite(o2["prediction_error"]),
          f"prediction error tracked on second tick: {o2['prediction_error']:.3f}", failures)
    alpha_before_err = rt2.alpha
    # An observation wildly different from anything predicted but still
    # inside the hard sensor ranges (out-of-range ticks are rejected as
    # invalid before the model sees them): the error must be large and
    # alpha must decay even though the model answered.
    obs_bad = obs[1].copy()
    obs_bad[0:12] = 2.0     # q, within +-2.6
    obs_bad[12:24] = 7.0    # qdot, within +-8
    obs_bad[24:36] = 100.0  # tau, within +-120
    o3 = rt2.step(obs_bad, baseline)
    check(o3["alpha"] < alpha_before_err,
          f"alpha decays on large prediction error: {alpha_before_err:.3f} -> {o3['alpha']:.3f} "
          f"(err {o3['prediction_error']:.2f})", failures)

    # --- latency (diagnostic) ------------------------------------------------
    lat = measure_latency(model, repeats=10)
    print(f"latency (tiny, CPU, batch=1, T=1): mean={lat['latency_mean_ms']:.2f}ms "
          f"p99={lat['latency_p99_ms']:.2f}ms budget=2.0ms "
          f"within_budget={lat['within_budget_mean']}")
    print("NOTE: 2ms budget applies to the deployed quantised full model on an "
          "onboard accelerator, not to this VM.")

    elapsed = time.time() - t_start
    print(f"== smoke test {'PASS' if not failures else 'FAIL'} in {elapsed:.1f}s "
          f"({len(failures)} failures) ==")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
