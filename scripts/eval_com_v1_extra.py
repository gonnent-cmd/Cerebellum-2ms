"""com_v1 extra eval (Muse78 suggestions, adopted 2026-12-29):
missing/posture transition-window error, estimator-bias injection
curve, result-side metrics, mass-vs-missing paired description.
Sequential non-overlapping windows over held-out (every 5th) eps.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from robot_control.model import CerebellarControlModel  # noqa: E402


def load(path):
    d = np.load(path)
    obs = d["obs"]
    if obs.shape[1] == 96:
        pad = np.tile(np.array([0.033, 0, 0], np.float32), (len(obs), 1))
        obs = np.concatenate([obs, pad], axis=1)
    return obs, d["action"], d["next_state"], \
        np.asarray(d["episode_lengths"], np.int64), \
        (d["episode_labels"] if "episode_labels" in d else None)


def tick_errors(model, norm, obs, act, nxt, lens, bias=0.0):
    """Per-tick normalised MSE (common39, com) for held-out eps.
    Returns list of (ep_idx, err39[T], errcom[T])."""
    obs_m, obs_s, nxt_m, nxt_s = norm
    out = []
    bounds = np.concatenate([[0], np.cumsum(lens)])
    with torch.no_grad():
        for i in range(len(lens)):
            if (i + 1) % 5 != 0:
                continue
            a, b = bounds[i], bounds[i + 1]
            o = obs[a:b].copy()
            if bias:
                o[:, 89:91] += bias
                o[:, 94:96] += bias
            o_n = (o - obs_m) / obs_s
            y = (nxt[a:b] - nxt_m) / nxt_s
            errs39, errscom = [], []
            for s in range(0, len(o) - 63, 64):
                pred, _, _ = model(
                    torch.from_numpy(o_n[s:s+64][None].astype(np.float32)),
                    issued_action=torch.from_numpy(
                        act[a+s:a+s+64][None].astype(np.float32)))
                e2 = (pred.numpy()[0].astype(np.float64) - y[s:s+64]) ** 2
                errs39.append(e2[:, :39].mean(axis=1))
                errscom.append(e2[:, 39:44].mean(axis=1))
            if errs39:
                out.append((i, np.concatenate(errs39),
                            np.concatenate(errscom)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="data/com_v1_extra_eval")
    args = ap.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, nd = ckpt["config"], ckpt["normalizer"]
    norm = (nd["obs_mean"], nd["obs_std"], nd["next_mean"], nd["next_std"])
    model = CerebellarControlModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    torch.set_num_threads(2)
    result = {}

    # Missing transition windows + per-cell worst + result-side.
    obs, act, nxt, lens, labels = load(
        ROOT / "data/g1_com_perturb_missing_v1.npz")
    errs = tick_errors(model, norm, obs, act, nxt, lens)
    buckets = {"pre[-50,0)": [], "post[0,25)": [], "post[25,100)": [],
               "rest": []}
    per_cell = {}
    bounds = np.concatenate([[0], np.cumsum(lens)])
    for i, e39, ecom in errs:
        cell, event = int(labels[i, 0]), int(labels[i, 1])
        for t in range(len(e39)):
            rel = t - event
            key = ("pre[-50,0)" if -50 <= rel < 0 else
                   "post[0,25)" if 0 <= rel < 25 else
                   "post[25,100)" if 25 <= rel < 100 else "rest")
            buckets[key].append((e39[t], ecom[t]))
        per_cell.setdefault(cell, []).append(
            (float(np.sqrt(e39.mean())), float(np.sqrt(ecom.mean()))))
    result["missing_transition"] = {
        k: {"rmse39": float(np.sqrt(np.mean([x[0] for x in v]))),
            "rmse_com": float(np.sqrt(np.mean([x[1] for x in v]))),
            "ticks": len(v)} for k, v in buckets.items() if v}
    result["missing_per_cell"] = {
        str(c): {"rmse39": float(np.mean([x[0] for x in v])),
                 "rmse_com": float(np.mean([x[1] for x in v])),
                 "eps": len(v)} for c, v in sorted(per_cell.items())}
    # Result-side over ALL missing eps (labels): survival post event,
    # torque saturation share post event.
    surv, sat = [], []
    for i in range(len(lens)):
        event = int(labels[i, 1])
        surv.append(max(0, int(lens[i]) - event))
        a = bounds[i] + event
        b = bounds[i + 1]
        if b > a:
            tau = np.abs(obs[a:b, 24:36])
            sat.append(float((tau > 100).mean()))
    result["missing_result_side"] = {
        "post_event_survival_ticks_median": float(np.median(surv)),
        "post_event_survival_ticks_p10": float(np.percentile(surv, 10)),
        "torque_gt100Nm_share_mean": float(np.mean(sat)) if sat else None}

    # Estimator-bias injection on merged-v2 held-out subset.
    obs2, act2, nxt2, lens2, _ = load(
        ROOT / "data/g1_stage3_merged_v2_com_v1.npz")
    curve = {}
    for bias in (0.0, 0.01, 0.02, 0.05, 0.10):
        errs = tick_errors(model, norm, obs2, act2, nxt2, lens2, bias=bias)
        e39 = np.concatenate([e[1] for e in errs])
        ecom = np.concatenate([e[2] for e in errs])
        curve[str(bias)] = {"rmse39_naive": float(np.sqrt(e39.mean())),
                            "rmse_com_naive": float(np.sqrt(ecom.mean()))}
    result["estimator_bias_curve"] = curve

    out = ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    lines = ["# com_v1 extra eval", "",
             "Missing transition windows: " +
             json.dumps(result["missing_transition"]),
             "", "Missing per-cell: " + json.dumps(result["missing_per_cell"]),
             "", "Result-side: " + json.dumps(result["missing_result_side"]),
             "", "Estimator-bias curve (bias m -> naive RMSE): " +
             json.dumps(curve)]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
