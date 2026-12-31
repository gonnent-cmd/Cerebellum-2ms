"""com_v1 grouped eval: common-39 converted RMSE + CoM dims + strata.

Primary (pre-registered): held-out every-5th episode of
g1_stage3_merged_v2_com_v1, common 39 dims converted per-dimension
to merged-v2 reference scale, vs v3 0.3559 / contact share 45.2%.
Strata: per-source every-5th held-out, same metrics + CoM physical.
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

GROUPS = {"q": (0, 12), "qdot": (12, 24), "rpy": (24, 27),
          "ang_vel": (27, 30), "lin_vel": (30, 33),
          "foot_fz": (33, 35), "foot_cop": (35, 39), "com": (39, 44)}
STRATA = {
    "normal": ["g1_babbling_v1_com_v1", "g1_stage3_curriculum_v1_com_v1",
               "g1_babbling_v2_com_v1", "g1_stage3_curriculum_v2_com_v1",
               "g1_phase3_initstate_v1_com_v1",
               "g1_phase3_curriculum_v1_com_v1",
               "g1_phase3_target_v1_com_v1"],
    "passive": ["g1_phase3_push_v1_com_v1", "g1_com_perturb_passive_v1"],
    "mass": ["g1_phase3_domain_v1_com_v1", "g1_com_perturb_mass_v1"],
    "missing": ["g1_com_perturb_missing_v1"],
    "posture": ["g1_com_posture_v1"],
}


def eval_file(model, path, norm, seq_len, stride, batch=32):
    obs_m, obs_s, nxt_m, nxt_s = norm
    d = np.load(path)
    obs, act, nxt, lens = d["obs"], d["action"], d["next_state"], \
        np.asarray(d["episode_lengths"], dtype=np.int64)
    if obs.shape[1] == 96:  # pre-addendum source: pad desired-com home
        pad = np.tile(np.array([0.033, 0, 0], np.float32), (len(obs), 1))
        obs = np.concatenate([obs, pad], axis=1)
    assert obs.shape[1] == 99, obs.shape
    starts, offset = [], 0
    for i, length in enumerate(lens):
        if (i + 1) % 5 == 0:
            starts.extend(range(offset, offset + int(length) - seq_len + 1,
                                stride))
        offset += int(length)
    sq = np.zeros(44, dtype=np.float64)
    sq_phys_com = np.zeros(5, dtype=np.float64)
    n = 0
    with torch.no_grad():
        for s0 in range(0, len(starts), batch):
            idx = np.stack([np.arange(s, s + seq_len)
                            for s in starts[s0:s0 + batch]])
            o = (obs[idx] - obs_m) / obs_s
            y = (nxt[idx] - nxt_m) / nxt_s
            pred, _, _ = model(torch.from_numpy(o.astype(np.float32)),
                               issued_action=torch.from_numpy(
                                   act[idx].astype(np.float32)))
            err2 = (pred.numpy().astype(np.float64) - y) ** 2
            sq += err2.sum(axis=(0, 1))
            phys = (pred.numpy()[:, :, 39:44] * nxt_s[39:44] + nxt_m[39:44]
                    - nxt[idx][:, :, 39:44])
            sq_phys_com += (phys.astype(np.float64) ** 2).sum(axis=(0, 1))
            n += err2.shape[0] * err2.shape[1]
    return sq, sq_phys_com, n, len(starts)


def summarise(sq, sq_phys, n, ratio39):
    conv39 = sq[:39] * ratio39 ** 2
    rmse39 = float(np.sqrt(conv39.sum() / (n * 39)))
    contact_share = float(conv39[33:39].sum() / conv39.sum())
    groups = {}
    for name, (a, b) in GROUPS.items():
        if name == "com":
            groups[name] = float(np.sqrt(sq[a:b].sum() / (n * (b - a))))
        else:
            groups[name] = float(np.sqrt(conv39[a:b].sum() / (n * (b - a))))
    return {"common39_converted_rmse": rmse39,
            "contact_mse_share_common39": contact_share,
            "groups_converted_rmse_com_naive": groups,
            "com_physical_rmse": [float(np.sqrt(v / n)) for v in sq_phys],
            "ticks": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="data/com_v1_grouped_eval")
    args = ap.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, norm_d = ckpt["config"], ckpt["normalizer"]
    norm = (norm_d["obs_mean"], norm_d["obs_std"],
            norm_d["next_mean"], norm_d["next_std"])
    seq_len = int(cfg["training"].get("seq_len", 64))
    stride = int(cfg["training"].get("stride", seq_len))
    ref = json.loads((ROOT / "data/g1_stage3_merged_v2.npz.stats.json")
                     .read_text())
    ref_std = np.asarray(ref["next_state"]["std"], dtype=np.float64)
    ratio39 = np.asarray(norm[3][:39], dtype=np.float64) / ref_std
    model = CerebellarControlModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    torch.set_num_threads(2)

    result = {"ckpt": args.ckpt}
    sq, sqp, n, nw = eval_file(
        model, ROOT / "data/g1_stage3_merged_v2_com_v1.npz", norm,
        seq_len, stride)
    result["primary_merged_v2_heldout"] = summarise(sq, sqp, n, ratio39)
    result["primary_merged_v2_heldout"]["windows"] = nw
    print("primary", json.dumps(result["primary_merged_v2_heldout"],
                                indent=1), flush=True)
    result["strata"] = {}
    for stratum, names in STRATA.items():
        sq_t = np.zeros(44); sqp_t = np.zeros(5); n_t = 0
        for name in names:
            sq, sqp, n, _ = eval_file(model, ROOT / "data" / f"{name}.npz",
                                      norm, seq_len, stride)
            sq_t += sq; sqp_t += sqp; n_t += n
        result["strata"][stratum] = summarise(sq_t, sqp_t, n_t, ratio39)
        print(stratum, json.dumps(result["strata"][stratum], indent=1),
              flush=True)
    out = ROOT / args.out
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    p = result["primary_merged_v2_heldout"]
    lines = [f"# com_v1 grouped eval: {args.ckpt}", "",
             f"Primary common-39 converted RMSE **{p['common39_converted_rmse']:.4f}** "
             f"vs v3 0.3559; contact share {p['contact_mse_share_common39']:.1%} "
             f"vs v3 45.2%; CoM naive RMSE {p['groups_converted_rmse_com_naive']['com']:.4f}; "
             f"CoM physical RMSE (rel_x, rel_y, h, vel_x, vel_y) "
             f"{[round(v,4) for v in p['com_physical_rmse']]}", "",
             "| stratum | common39 RMSE | contact share | com naive | com phys rel/vel |",
             "|---|---|---|---|---|"]
    for s, r in result["strata"].items():
        lines.append(f"| {s} | {r['common39_converted_rmse']:.4f} | "
                     f"{r['contact_mse_share_common39']:.1%} | "
                     f"{r['groups_converted_rmse_com_naive']['com']:.4f} | "
                     f"{r['com_physical_rmse'][0]:.4f}/{r['com_physical_rmse'][3]:.4f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("wrote", out.with_suffix(".md"))


if __name__ == "__main__":
    main()
