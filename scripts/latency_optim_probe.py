"""Latency optimisation probe for the batch-1 runtime tick (2026-12-26).

Morning integration test (shadow baseline) measured median ~6 ms /
p95 ~34 ms per tick on this 1.5-core VM for trunk+inverse only.
This probe measures the FULL tick (trunk + inverse head + forward
head conditioned on issued action, as RealTimeCerebellum.step runs)
under variants that do not change the trained weights' semantics:

  A threads=2, no_grad        (current integration-test setting)
  B threads=1, no_grad
  C threads=1, inference_mode
  D threads=1, inference_mode, dynamic int8 quantisation of Linear

Equivalence: each variant replays the same fixed input sequence from
a fresh hidden state; max abs diff of bounded inverse action and
forward prediction vs variant A is reported. Quantisation is the
only variant allowed to differ, and by how much is the point.

VM numbers are diagnostic only; the 2 ms budget is for the quantised
model on an onboard accelerator. What transfers is the ranking and
the tail behaviour, not the absolute ms.

Run: .venv-torch/bin/python scripts/latency_optim_probe.py
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_control.model import CerebellarControlModel, bound_inverse_action

CKPT = ROOT / "checkpoints/g1_mid_stage3_v3_best.pt"
TICKS = 1500
WARMUP = 200
ROUNDS = 3


def load_model():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = CerebellarControlModel(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def make_inputs():
    rng = np.random.default_rng(20261226)
    obs = rng.standard_normal((TICKS, 1, 1, 89)).astype(np.float32)
    issued = np.tile(
        np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8 + [0.0] * 3,
                 dtype=np.float32).reshape(1, 1, 1, 27), (TICKS, 1, 1, 1))
    return torch.from_numpy(obs), torch.from_numpy(issued)


def run_sequence(model, obs, issued, inference_mode=False, collect=False):
    """Replay sequence tick by tick; return (lat_ms list, outputs|None)."""
    ctx = torch.inference_mode() if inference_mode else torch.no_grad()
    lat, outs = [], []
    hidden = None
    with ctx:
        for t in range(TICKS):
            t0 = time.perf_counter()
            state, hidden = model.trunk_state(obs[t], hidden)
            inv = bound_inverse_action(model.inverse_head(state))
            fwd = model.predict_forward(state, issued[t])
            lat.append((time.perf_counter() - t0) * 1000.0)
            if collect:
                outs.append((inv.clone(), fwd.clone()))
    return lat[WARMUP:], outs


def stats(lat):
    a = np.array(lat)
    return {"median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "mean_ms": round(float(np.mean(a)), 3)}


def main():
    obs, issued = make_inputs()
    base = load_model()
    quant = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    quant.eval()
    # E: int8 everywhere except the forward head kept fp32 — the
    # forward prediction is the health signal, so its quantisation
    # noise is the part that can swamp the 0.5 error threshold.
    quant_hybrid = torch.quantization.quantize_dynamic(
        copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    quant_hybrid.forward_head = copy.deepcopy(base.forward_head)
    quant_hybrid.eval()

    variants = [
        ("A_threads2_no_grad", base, 2, False),
        ("B_threads1_no_grad", base, 1, False),
        ("C_threads1_inference_mode", base, 1, True),
        ("D_threads1_inference_int8_linear", quant, 1, True),
        ("E_threads1_inference_int8_fwd_fp32", quant_hybrid, 1, True),
    ]

    # Equivalence first (single replay each, fresh hidden).
    ref_inv = ref_fwd = None
    equiv = {}
    for name, model, threads, imode in variants:
        torch.set_num_threads(threads)
        _, outs = run_sequence(model, obs, issued, imode, collect=True)
        inv = torch.cat([o[0].reshape(-1) for o in outs])
        fwd = torch.cat([o[1].reshape(-1) for o in outs])
        if ref_inv is None:
            ref_inv, ref_fwd = inv, fwd
            equiv[name] = {"inv_max_abs_diff": 0.0, "fwd_max_abs_diff": 0.0}
        else:
            d_inv = (inv - ref_inv).abs()
            d_fwd = (fwd - ref_fwd).abs()
            per_tick_fwd = d_fwd.reshape(TICKS, -1).max(dim=1).values
            equiv[name] = {
                "inv_max_abs_diff": float(d_inv.max()),
                "inv_rmse_diff": float(torch.sqrt((d_inv ** 2).mean())),
                "fwd_max_abs_diff": float(d_fwd.max()),
                "fwd_rmse_diff": float(torch.sqrt((d_fwd ** 2).mean())),
                "fwd_p95_abs_diff": float(torch.quantile(d_fwd, 0.95)),
                "fwd_max_abs_diff_first100_ticks":
                    float(per_tick_fwd[:100].max()),
                "fwd_max_abs_diff_last100_ticks":
                    float(per_tick_fwd[-100:].max()),
            }
        print(name, "equiv", equiv[name], flush=True)

    # Latency: rotate variant order each round to spread VM noise.
    pooled = {name: [] for name, *_ in variants}
    per_round = {name: [] for name, *_ in variants}
    for r in range(ROUNDS):
        order = variants[r:] + variants[:r]
        for name, model, threads, imode in order:
            torch.set_num_threads(threads)
            lat, _ = run_sequence(model, obs, issued, imode)
            pooled[name].extend(lat)
            per_round[name].append(stats(lat))
            print(f"round{r}", name, per_round[name][-1], flush=True)

    result = {
        "probe": "batch-1 full-tick latency optimisation, 5.7M v3 ckpt",
        "date": "2026-12-26",
        "ticks_per_run": TICKS, "warmup_discarded": WARMUP,
        "rounds": ROUNDS,
        "note": "VM diagnostic only; 2 ms budget is quantised model on "
                "onboard accelerator. Full tick = trunk+inverse+forward "
                "(morning integration test timed trunk+inverse only).",
        "variants": {name: {"pooled": stats(pooled[name]),
                            "per_round": per_round[name],
                            "equivalence_vs_A": equiv[name]}
                     for name, *_ in variants},
    }
    out = ROOT / "data/latency_optim_probe_2026-12-26.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
