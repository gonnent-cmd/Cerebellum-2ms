"""Merge merged v2 + Phase 3 batches 1-5 into merged v3.

Order preserved (v2 episodes first, then batches in plan order) so
the every-5th-episode held-out split draws from every source.
Written uncompressed (np.savez) so train.py can memmap members.
Episode labels are dropped (schemas differ per batch; summaries
and audits beside each source file keep them).
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["g1_stage3_merged_v2", "g1_phase3_push_v1",
           "g1_phase3_initstate_v1", "g1_phase3_domain_v1",
           "g1_phase3_curriculum_v1", "g1_phase3_target_v1"]


def main():
    obs, act, nxt, lens, manifest = [], [], [], [], []
    for name in SOURCES:
        d = np.load(ROOT / "data" / f"{name}.npz")
        assert np.isfinite(d["obs"]).all()
        obs.append(d["obs"]); act.append(d["action"])
        nxt.append(d["next_state"]); lens.append(d["episode_lengths"])
        manifest.append({"source": name, "episodes": int(len(d["episode_lengths"])),
                         "ticks": int(len(d["obs"]))})
        print(name, manifest[-1], flush=True)
    obs = np.concatenate(obs).astype(np.float32)
    act = np.concatenate(act).astype(np.float32)
    nxt = np.concatenate(nxt).astype(np.float32)
    lens = np.concatenate(lens).astype(np.int64)
    assert int(lens.sum()) == len(obs)
    out = ROOT / "data" / "g1_stage3_merged_v3.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, obs=obs, action=act, next_state=nxt,
             episode_lengths=lens)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, out)
    summary = {"episodes": int(len(lens)), "ticks": int(len(obs)),
               "sources": manifest}
    (ROOT / "data" / "g1_stage3_merged_v3_summary.json").write_text(
        json.dumps(summary, indent=2))
    print("saved", out, summary["episodes"], "episodes",
          summary["ticks"], "ticks")


if __name__ == "__main__":
    main()
