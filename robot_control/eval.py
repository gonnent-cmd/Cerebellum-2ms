"""Evaluation: prediction error, tracking error, alpha health, latency.

Metrics (all on normalised or de-normalised values as noted):
  * forward_rmse  — RMSE of the forward head's next-state prediction.
                    This is also the cerebellar health signal: a sudden
                    rise means the model no longer understands the body.
  * inverse_rmse  — std-normalised RMSE of the bounded inverse action vs
                    the (physical) teacher action; pass action_std. Without
                    it, physical RMSE (not comparable across dims).
  * alpha         — cerebellar weight implied by the prediction error:
                    alpha = exp(-err / err_scale), clipped to [0, 1].
                    alpha near 1 = trust the model; near 0 = fall back to
                    the spinal baseline (smoothly, over 20-50ms, per design).
  * latency       — single-step forward-pass time, mean and p99, compared
                    against the 2ms budget. Reported, never enforced here:
                    on a CPU VM the full model will be far over budget.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import bound_inverse_action


@torch.no_grad()
def evaluate(model, loader, device: str = "cpu", err_scale: float = 0.5, action_std=None):
    model.eval()
    fwd_errs, inv_errs = [], []
    for obs, action, next_state in loader:
        obs, action, next_state = obs.to(device), action.to(device), next_state.to(device)
        fwd, inv_raw, _ = model(obs, issued_action=action)
        inv = bound_inverse_action(inv_raw)
        fwd_errs.append(F.mse_loss(fwd, next_state, reduction="none").mean(dim=(1, 2)).cpu())
        if action_std is not None:
            inv, action = inv / action_std, action / action_std
        inv_errs.append(F.mse_loss(inv, action, reduction="none").mean(dim=(1, 2)).cpu())
    fwd_rmse = float(torch.cat(fwd_errs).mean().sqrt())
    inv_rmse = float(torch.cat(inv_errs).mean().sqrt())
    alpha = float(np.exp(-fwd_rmse / err_scale))
    return {
        "forward_rmse": fwd_rmse,
        "inverse_rmse": inv_rmse,
        "alpha_from_prediction_error": min(1.0, max(0.0, alpha)),
    }


@torch.no_grad()
def measure_latency(model, device: str = "cpu", input_dim: int = 89,
                    warmup: int = 5, repeats: int = 20) -> dict:
    """Time a single-tick forward pass (batch 1, seq len 1).

    Returns mean / p99 in milliseconds. The 2ms budget applies to the
    deployed, quantised model on an onboard accelerator — on this VM the
    number is diagnostic only.
    """
    model.eval()
    x = torch.zeros(1, 1, input_dim, device=device)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    return {
        "latency_mean_ms": float(times.mean()),
        "latency_p99_ms": float(np.percentile(times, 99)),
        "latency_max_ms": float(times.max()),
        "budget_ms": 2.0,
        "within_budget_mean": bool(times.mean() <= 2.0),
    }
