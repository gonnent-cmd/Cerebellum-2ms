"""Merge com_v1 sources -> merged (96/44) + merged-v2-equivalent subset.

Order: v2 composition first (babbling/curriculum v1+v2) so the
merged_v2_com_v1 file's every-5th held-out matches the phase3 eval
episodes; then phase3 batches, then perturbation batches.
Uncompressed savez for train.py memmap.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V2_SOURCES = ["g1_babbling_v1_com_v1", "g1_stage3_curriculum_v1_com_v1",
              "g1_babbling_v2_com_v1", "g1_stage3_curriculum_v2_com_v1"]
REST = ["g1_phase3_push_v1_com_v1", "g1_phase3_initstate_v1_com_v1",
        "g1_phase3_domain_v1_com_v1", "g1_phase3_curriculum_v1_com_v1",
        "g1_phase3_target_v1_com_v1", "g1_com_perturb_mass_v1",
        "g1_com_perturb_passive_v1", "g1_com_perturb_missing_v1",
        "g1_com_posture_v1"]


def merge(names, out_name):
    # Streaming merge (full concat OOM-killed 2026-12-29): preallocate
    # memmap .npy files, fill per source, zip-store them uncompressed.
    import zipfile
    manifest, total_ticks, total_eps = [], 0, 0
    shapes = {}
    for name in names:
        d = np.load(ROOT / "data" / f"{name}.npz")
        assert d["obs"].shape[1] in (96, 99) and d["next_state"].shape[1] == 44
        shapes[name] = (len(d["obs"]), len(d["episode_lengths"]),
                        d["obs"].shape[1])
        total_ticks += len(d["obs"]); total_eps += len(d["episode_lengths"])
        manifest.append({"source": name,
                         "episodes": int(len(d["episode_lengths"])),
                         "ticks": int(len(d["obs"]))})
        print(name, manifest[-1], flush=True)
        d.close()
    tmpdir = ROOT / "data" / ".merge_tmp"
    tmpdir.mkdir(exist_ok=True)
    arrs = {
        "obs": np.lib.format.open_memmap(tmpdir / "obs.npy", mode="w+",
                                         dtype=np.float32,
                                         shape=(total_ticks, 99)),
        "action": np.lib.format.open_memmap(tmpdir / "action.npy", mode="w+",
                                            dtype=np.float32,
                                            shape=(total_ticks, 27)),
        "next_state": np.lib.format.open_memmap(
            tmpdir / "next_state.npy", mode="w+", dtype=np.float32,
            shape=(total_ticks, 44)),
        "episode_lengths": np.lib.format.open_memmap(
            tmpdir / "episode_lengths.npy", mode="w+", dtype=np.int64,
            shape=(total_eps,)),
    }
    row = ep = 0
    for name in names:
        d = np.load(ROOT / "data" / f"{name}.npz")
        n, ne, dim = shapes[name]
        assert np.isfinite(d["obs"]).all()
        arrs["obs"][row:row+n, :dim] = d["obs"]
        if dim == 96:  # pad desired-com home + double support
            arrs["obs"][row:row+n, 96:99] = np.array(
                [0.033, 0.0, 0.0], dtype=np.float32)
        arrs["action"][row:row+n] = d["action"]
        arrs["next_state"][row:row+n] = d["next_state"]
        arrs["episode_lengths"][ep:ep+ne] = d["episode_lengths"]
        row += n; ep += ne
        d.close()
    for a in arrs.values():
        a.flush()
    del arrs
    out = ROOT / "data" / out_name
    tmp = out.with_suffix(".tmp.npz")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for key in ("obs", "action", "next_state", "episode_lengths"):
            z.write(tmpdir / f"{key}.npy", arcname=f"{key}.npy")
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, out)
    for key in ("obs", "action", "next_state", "episode_lengths"):
        (tmpdir / f"{key}.npy").unlink(missing_ok=True)
    lens = np.zeros(total_eps, dtype=np.int64)  # for summary below
    obs = np.zeros((total_ticks, 1))
    summary = {"episodes": int(len(lens)), "ticks": int(len(obs)),
               "sources": manifest}
    (ROOT / "data" / out_name.replace(".npz", "_summary.json")).write_text(
        json.dumps(summary, indent=2))
    print("saved", out, summary["episodes"], "eps", summary["ticks"], "ticks")


if __name__ == "__main__":
    merge(V2_SOURCES, "g1_stage3_merged_v2_com_v1.npz")
    merge(V2_SOURCES + REST, "g1_stage3_merged_com_v1.npz")
