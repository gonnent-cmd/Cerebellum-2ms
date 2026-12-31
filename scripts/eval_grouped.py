"""Grouped forward-error + alpha-calibration evaluation on a FIXED held-out set.

Why this exists (2026-12-16): phase-2 training reports a single
val_forward_rmse (epoch 6: 0.4564 vs phase-1 best 0.4536). That number
cannot say whether the plateau is contact terms (Fz/CoP, partly
unpredictable at impact), joint terms (q/qdot, learnable), or base
terms -- and the decision it feeds (bigger model vs data rebalance)
depends on exactly that split. It also cannot calibrate alpha: the
design says alpha must use per-group error excluding impact ticks,
not one blended RMSE (audit 2026-12-12).

Fixed-comparison rules enforced here:
  * Held-out episodes are every 5th episode of the GIVEN .npz, the
    same split training used. Point it at merged v2 to compare phase
    checkpoints like-for-like; do not compare numbers across datasets.
  * Normalisers come from the CHECKPOINT, never refit on the eval
    data (refitting would silently rescale every RMSE).
  * Window seq_len/stride come from the checkpoint config, matching
    the training-time val loader, so the overall RMSE here should
    reproduce the training log's val_forward_rmse for that checkpoint.

Outputs (JSON + markdown): overall RMSE, per-group RMSE and share of
total MSE, per-group persistence baseline (predict next = current,
in normalised next-state space), RMSE excluding the top 1% |Fz|
impact ticks, and an alpha err_scale suggestion from the per-window
non-contact RMSE distribution (scale so median alpha = 0.8; a
suggestion to review, never applied automatically).

Usage (after phase 2 completes; do NOT run alongside training on
this 1.5-CPU VM -- it would steal the training core):
  .venv-torch/bin/python scripts/eval_grouped.py \
      --data data/g1_stage3_merged_v2.npz \
      --ckpt checkpoints/g1_mid_stage3_v2_best.pt \
      --out data/phase2_grouped_eval
  python3 scripts/eval_grouped.py --self-test   # numpy-only math check

Cross-normaliser comparison (added 2026-12-17): a checkpoint trained
with refit normalisers (v3) scores in its own scale, so its naive
RMSE is NOT comparable to a checkpoint scored in the v2 scale
(0.3876). Pass --reference-stats data/g1_stage3_merged_v2.npz.stats.json
to also report every number converted per dimension to that reference
scale: normalised MSE_dim x (ckpt_next_std_dim / reference_std_dim)^2.
The checkpoint's own next_std is used (the exact scale the errors were
scored in), not the training data's stats file. Group RMSEs alone
cannot be converted exactly after the fact, which is why this lives
here where the per-dimension squared errors still exist.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Forward-target groups (model.FORWARD_SLICES, duplicated as literals
# so --self-test runs without importing torch via robot_control).
GROUPS = {
    "q_next": (0, 12),
    "qdot_next": (12, 24),
    "rpy_next": (24, 27),
    "ang_vel_next": (27, 30),
    "lin_vel_next": (30, 33),
    "foot_fz_next": (33, 35),
    "foot_cop_next": (35, 39),
}
CONTACT_GROUPS = ("foot_fz_next", "foot_cop_next")
# Obs indices of the 39 forward fields, for the persistence baseline
# (same mapping as robot_control/inference.py).
OBS_IDX_FOR_FORWARD = (
    list(range(0, 24)) + [36, 37, 38, 42, 43, 44, 39, 40, 41,
                           48, 49, 52, 53, 54, 55]
)
assert len(OBS_IDX_FOR_FORWARD) == 39


def group_stats(sq_err_sum: np.ndarray, n_ticks: int) -> dict:
    """Per-group RMSE + share of total MSE from summed squared errors.

    sq_err_sum: (39,) sum over ticks of squared normalised error.
    Share weights each group by its dim count, i.e. its contribution
    to the blended MSE the training log reports.
    """
    total_mse = float(sq_err_sum.sum()) / (n_ticks * 39)
    out = {}
    for name, (a, b) in GROUPS.items():
        mse = float(sq_err_sum[a:b].sum()) / (n_ticks * (b - a))
        out[name] = {
            "rmse": float(np.sqrt(mse)),
            "mse_share": float(sq_err_sum[a:b].sum() / sq_err_sum.sum())
            if sq_err_sum.sum() > 0 else 0.0,
            "dims": b - a,
        }
    return {"overall_rmse": float(np.sqrt(total_mse)), "groups": out}


def convert_sq(sq_err_sum: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Rescale summed squared normalised errors to a reference scale.

    ratio[d] = ckpt_next_std[d] / reference_std[d]. Physical error is
    err_norm * ckpt_std; in reference units that is err_norm * ratio,
    so squared errors scale by ratio^2, per dimension.
    """
    assert sq_err_sum.shape == (39,) and ratio.shape == (39,)
    assert np.all(np.isfinite(ratio)) and np.all(ratio > 0)
    return sq_err_sum * ratio ** 2


def alpha_scale_suggestion(window_rmse: np.ndarray,
                           median_alpha: float = 0.8) -> dict:
    """err_scale so alpha=exp(-err/scale) hits median_alpha at the
    median per-window error. Percentiles show how wide alpha swings."""
    pct = {f"p{int(p)}": float(np.percentile(window_rmse, p))
           for p in (10, 50, 90, 99)}
    scale = pct["p50"] / (-np.log(median_alpha)) if pct["p50"] > 0 else None
    return {"window_rmse_percentiles": pct,
            "suggested_err_scale_for_median_alpha_0.8": scale}


def self_test() -> None:
    rng = np.random.default_rng(0)
    err = rng.normal(size=(1000, 39))
    err[:, 33:35] *= 3.0  # contact Fz three times worse
    stats = group_stats((err ** 2).sum(axis=0), 1000)
    assert abs(stats["groups"]["foot_fz_next"]["rmse"] - 3.0) < 0.15
    assert abs(stats["groups"]["q_next"]["rmse"] - 1.0) < 0.1
    shares = sum(g["mse_share"] for g in stats["groups"].values())
    assert abs(shares - 1.0) < 1e-9, shares
    # Blended RMSE must equal the plain RMSE over all entries.
    assert abs(stats["overall_rmse"] - float(np.sqrt((err ** 2).mean()))) < 1e-9
    a = alpha_scale_suggestion(np.full(100, 0.2))
    assert abs(a["suggested_err_scale_for_median_alpha_0.8"]
               - 0.2 / (-np.log(0.8))) < 1e-9
    # Conversion: uniform ratio 0.8 must scale every RMSE by exactly 0.8
    # and leave MSE shares unchanged; ratio 1 is the identity.
    sq = (err ** 2).sum(axis=0)
    conv = group_stats(convert_sq(sq, np.full(39, 0.8)), 1000)
    assert abs(conv["overall_rmse"] - 0.8 * stats["overall_rmse"]) < 1e-12
    for name in GROUPS:
        assert abs(conv["groups"][name]["mse_share"]
                   - stats["groups"][name]["mse_share"]) < 1e-12
    assert np.allclose(convert_sq(sq, np.ones(39)), sq)
    # Non-uniform: doubling one dim's ratio quadruples only its MSE.
    r = np.ones(39); r[0] = 2.0
    assert convert_sq(sq, r)[0] == 4.0 * sq[0]
    assert np.allclose(convert_sq(sq, r)[1:], sq[1:])
    print("self-test OK:", json.dumps(
        {k: round(v["rmse"], 3) for k, v in stats["groups"].items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ckpt")
    ap.add_argument("--out", help="output prefix (.json/.md written)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=0,
                    help="cap windows for a smoke run (0 = all)")
    ap.add_argument("--reference-stats",
                    help="stats.json whose next_state std defines the "
                         "reference scale; adds per-dimension converted "
                         "results comparable to checkpoints scored in "
                         "that scale")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    assert args.data and args.ckpt, "--data and --ckpt required"

    import torch
    from robot_control.model import CerebellarControlModel

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    norm = ckpt["normalizer"]
    obs_mean, obs_std = norm["obs_mean"], norm["obs_std"]
    next_mean, next_std = norm["next_mean"], norm["next_std"]
    seq_len = int(cfg["training"].get("seq_len", 64))
    stride = int(cfg["training"].get("stride", seq_len))

    ratio = None
    if args.reference_stats:
        with open(args.reference_stats) as f:
            ref_std = np.asarray(json.load(f)["next_state"]["std"],
                                 dtype=np.float64)
        assert ref_std.shape == (39,) and np.all(ref_std > 0), \
            f"bad reference std in {args.reference_stats}"
        ratio = np.asarray(next_std, dtype=np.float64) / ref_std
        print(f"reference scale {args.reference_stats}: ratio "
              f"mean {ratio.mean():.4f} median {np.median(ratio):.4f} "
              f"min {ratio.min():.4f} max {ratio.max():.4f}")

    d = np.load(args.data)
    obs, action, nxt = d["obs"], d["action"], d["next_state"]
    lens = np.asarray(d["episode_lengths"], dtype=np.int64)
    # Fixed held-out: every 5th episode, exactly as training split it.
    starts, offset = [], 0
    for i, length in enumerate(lens):
        if (i + 1) % 5 == 0:
            starts.extend(range(offset, offset + int(length) - seq_len + 1,
                                stride))
        offset += int(length)
    if args.max_windows:
        starts = starts[:args.max_windows]
    print(f"held-out windows: {len(starts)} (seq_len={seq_len} "
          f"stride={stride}, episodes={len(lens)})")

    # Impact threshold from held-out ticks only: top 1% of max |Fz|.
    val_rows = np.concatenate([
        np.arange(int(lens[:i].sum()), int(lens[:i + 1].sum()))
        for i in range(len(lens)) if (i + 1) % 5 == 0])
    fz_max = np.abs(nxt[val_rows][:, 33:35]).max(axis=1)
    fz_thresh = float(np.percentile(fz_max, 99))

    model = CerebellarControlModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    sq = np.zeros(39, dtype=np.float64)          # model, all ticks
    sq_noimp = np.zeros(39, dtype=np.float64)    # model, non-impact
    sq_persist = np.zeros(39, dtype=np.float64)  # persistence, all
    n_ticks = n_noimp = 0
    window_rmse_noncontact = []
    window_rmse_noncontact_conv = []
    noncontact = np.ones(39, dtype=bool)
    for name in CONTACT_GROUPS:
        a, b = GROUPS[name]
        noncontact[a:b] = False

    with torch.no_grad():
        for s0 in range(0, len(starts), args.batch):
            batch_starts = starts[s0:s0 + args.batch]
            idx = np.stack([np.arange(s, s + seq_len)
                            for s in batch_starts])          # (B,T)
            o = (obs[idx] - obs_mean) / obs_std
            y = (nxt[idx] - next_mean) / next_std
            pred, _, _ = model(torch.from_numpy(o.astype(np.float32)),
                               issued_action=torch.from_numpy(
                                   action[idx].astype(np.float32)))
            err2 = (pred.numpy().astype(np.float64) - y) ** 2  # (B,T,39)
            persist = (obs[idx][:, :, OBS_IDX_FOR_FORWARD]
                       - next_mean) / next_std
            sq += err2.sum(axis=(0, 1))
            sq_persist += ((persist - y) ** 2).sum(axis=(0, 1))
            impact = np.abs(nxt[idx][:, :, 33:35]).max(axis=2) > fz_thresh
            keep = ~impact
            sq_noimp += (err2 * keep[:, :, None]).sum(axis=(0, 1))
            n_ticks += err2.shape[0] * err2.shape[1]
            n_noimp += int(keep.sum())
            window_rmse_noncontact.extend(np.sqrt(
                err2[:, :, noncontact].mean(axis=(1, 2))).tolist())
            if ratio is not None:
                window_rmse_noncontact_conv.extend(np.sqrt(
                    (err2 * ratio ** 2)[:, :, noncontact]
                    .mean(axis=(1, 2))).tolist())
            if (s0 // args.batch) % 50 == 0:
                print(f"  {s0}/{len(starts)} windows", flush=True)

    result = {
        "data": args.data, "ckpt": args.ckpt,
        "ckpt_epoch": ckpt.get("epoch"),
        "ckpt_val_metrics": ckpt.get("val_metrics"),
        "windows": len(starts), "ticks": n_ticks,
        "fz_impact_threshold_n": fz_thresh,
        "model": group_stats(sq, n_ticks),
        "model_excluding_top1pct_fz": group_stats(sq_noimp, n_noimp),
        "persistence_baseline": group_stats(sq_persist, n_ticks),
        "alpha_noncontact": alpha_scale_suggestion(
            np.asarray(window_rmse_noncontact)),
        "note": ("Normalisers from checkpoint; held-out = every 5th "
                 "episode of --data. Compare only within same --data."),
    }
    if ratio is not None:
        result["reference_scale"] = {
            "reference_stats": args.reference_stats,
            "ratio_ckpt_std_over_reference_std": {
                "mean": float(ratio.mean()),
                "median": float(np.median(ratio)),
                "min": float(ratio.min()), "max": float(ratio.max()),
                "per_dim": [float(x) for x in ratio],
            },
            "model": group_stats(convert_sq(sq, ratio), n_ticks),
            "model_excluding_top1pct_fz": group_stats(
                convert_sq(sq_noimp, ratio), n_noimp),
            "persistence_baseline": group_stats(
                convert_sq(sq_persist, ratio), n_ticks),
            "alpha_noncontact": alpha_scale_suggestion(
                np.asarray(window_rmse_noncontact_conv)),
            "note": ("Per-dimension conversion to the reference "
                     "normaliser scale; THESE are the numbers "
                     "comparable to checkpoints scored in that scale "
                     "(e.g. v2 best 0.3876). Top-level numbers are in "
                     "the checkpoint's own scale."),
        }
    print(json.dumps(result, indent=2, default=float))
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(result, f, indent=2, default=float)
        lines = [f"# Grouped forward eval: {args.ckpt} on {args.data}",
                 "", f"Overall RMSE {result['model']['overall_rmse']:.4f} "
                 f"(persistence "
                 f"{result['persistence_baseline']['overall_rmse']:.4f}; "
                 f"excluding top-1% Fz "
                 f"{result['model_excluding_top1pct_fz']['overall_rmse']:.4f})",
                 "", "| group | RMSE | MSE share | persistence RMSE |",
                 "|---|---|---|---|"]
        for name in GROUPS:
            g = result["model"]["groups"][name]
            p = result["persistence_baseline"]["groups"][name]
            lines.append(f"| {name} | {g['rmse']:.4f} | "
                         f"{g['mse_share']:.1%} | {p['rmse']:.4f} |")
        if ratio is not None:
            ref = result["reference_scale"]
            lines += ["",
                      f"Converted to reference scale "
                      f"({args.reference_stats}): overall RMSE "
                      f"{ref['model']['overall_rmse']:.4f} (persistence "
                      f"{ref['persistence_baseline']['overall_rmse']:.4f}; "
                      f"excluding top-1% Fz "
                      f"{ref['model_excluding_top1pct_fz']['overall_rmse']:.4f})"
                      " -- compare THESE against checkpoints scored in "
                      "that scale (e.g. v2 best 0.3876), not the naive "
                      "numbers above.",
                      "", "| group | converted RMSE | converted MSE share |",
                      "|---|---|---|"]
            for name in GROUPS:
                g = ref["model"]["groups"][name]
                lines.append(f"| {name} | {g['rmse']:.4f} | "
                             f"{g['mse_share']:.1%} |")
            lines += ["", f"Alpha (non-contact, reference scale): "
                      f"{json.dumps(ref['alpha_noncontact'])}"]
        lines += ["", f"Alpha (non-contact): "
                  f"{json.dumps(result['alpha_noncontact'])}",
                  "", result["note"]]
        with open(args.out + ".md", "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {args.out}.json / .md")


if __name__ == "__main__":
    main()
