"""Full com_v1 dataset audit: identity vs old sources, CoM coverage
per stratum, falls, next-state consistency. Writes md report."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OLD = {
    "g1_babbling_v1_com_v1": "g1_babbling_v1",
    "g1_stage3_curriculum_v1_com_v1": "g1_stage3_curriculum_v1",
    "g1_babbling_v2_com_v1": "g1_babbling_v2",
    "g1_stage3_curriculum_v2_com_v1": "g1_stage3_curriculum_v2",
    "g1_phase3_push_v1_com_v1": "g1_phase3_push_v1",
    "g1_phase3_initstate_v1_com_v1": "g1_phase3_initstate_v1",
    "g1_phase3_domain_v1_com_v1": "g1_phase3_domain_v1",
    "g1_phase3_curriculum_v1_com_v1": "g1_phase3_curriculum_v1",
    "g1_phase3_target_v1_com_v1": "g1_phase3_target_v1",
}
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
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


for name, old_name in OLD.items():
    d = np.load(ROOT / "data" / f"{name}.npz")
    o = np.load(ROOT / "data" / f"{old_name}.npz")
    same_len = np.array_equal(d["episode_lengths"], o["episode_lengths"])
    md = 0.0
    if len(d["obs"]) == len(o["obs"]):
        md = max(float(np.abs(d["obs"][:, :89] - o["obs"]).max()),
                 float(np.abs(d["action"] - o["action"]).max()),
                 float(np.abs(d["next_state"][:, :39]
                              - o["next_state"]).max()))
    log(f"identity {name}: eps {len(d['episode_lengths'])} vs "
        f"{len(o['episode_lengths'])}, ticks {len(d['obs'])} vs "
        f"{len(o['obs'])}, ep_lens_equal={same_len}, "
        f"shared-dims max abs diff={md}")

for stratum, names in STRATA.items():
    coms, falls, eps, ticks = [], 0, 0, 0
    for name in names:
        d = np.load(ROOT / "data" / f"{name}.npz")
        obs, lens = d["obs"], d["episode_lengths"]
        coms.append(obs[:, 89:96])
        eps += len(lens); ticks += len(obs)
        # fall proxy: episode ended before cap with tilt>0.6
        bounds = np.concatenate([[0], np.cumsum(lens)])
        for i in range(len(lens)):
            last = obs[bounds[i + 1] - 1]
            if lens[i] < 1000 and max(abs(last[36]), abs(last[37])) > 0.55:
                falls += 1
    com = np.concatenate(coms)
    log(f"stratum {stratum}: {eps} eps {ticks} ticks fall-proxy "
        f"{falls}/{eps} ({falls/eps:.1%})")
    log(f"  com_x[{com[:,0].min():.3f},{com[:,0].max():.3f}] "
        f"p1/p99 [{np.percentile(com[:,0],1):.3f},"
        f"{np.percentile(com[:,0],99):.3f}] "
        f"com_y[{com[:,1].min():.3f},{com[:,1].max():.3f}] "
        f"h[{com[:,2].min():.3f},{com[:,2].max():.3f}] "
        f"|vel|p99 {np.percentile(np.abs(com[:,3:5]),99):.2f} "
        f"max {np.abs(com[:,3:5]).max():.2f} "
        f"|capture|p99 {np.percentile(np.abs(com[:,5:7]),99):.3f} "
        f"max {np.abs(com[:,5:7]).max():.3f}")

for merged in ("g1_stage3_merged_v2_com_v1", "g1_stage3_merged_com_v1"):
    d = np.load(ROOT / "data" / f"{merged}.npz")
    obs, nxt, lens = d["obs"], d["next_state"], d["episode_lengths"]
    # Addendum 2: merged obs is 99-dim (96-dim sources padded at merge).
    assert obs.shape[1] == 99 and nxt.shape[1] == 44
    assert np.isfinite(obs).all() and np.isfinite(nxt).all()
    log(f"{merged}: obs{obs.shape} next{nxt.shape} {len(lens)} eps, "
        f"finite OK, yaw max {np.abs(obs[:,38]).max()}")

log("\nVerdict: see identity lines above; training may proceed if "
    "identity holds (or deviations are recorded as confounds).")
(ROOT / "data/com_v1_full_audit.md").write_text(
    "# com_v1 full dataset audit\n\n" + "\n".join(lines) + "\n")
print("wrote data/com_v1_full_audit.md")
