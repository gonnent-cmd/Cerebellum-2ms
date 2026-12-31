"""Oracle fusion-semantics eval for inverse-head label choice (2026-12-22).

Teacher audit (data/g1_teacher_push_v1_audit.md) found the spinal balance
offset projected to 8-dim synergy loses ~31% of its energy. Before any
inverse-head training, this eval asks what each fusion semantics would do
with a PERFECT (oracle) teacher, on the shadow-eval push grid
(4 directions x {25,50,75,100,150} N x seeds {0,1,2}, 0.2 s push at
t=1.0 s, 6 s trial, neutral excitation, CPG off):

  spinal_only       neutral synergy + spinal offset via extra_q_offset
                    (current baseline; alpha=0)
  synergy_replace   synergy = clip(0.5 + pinv(M) @ spinal_offset), NO
                    extra offset. I.e. alpha=1 replacement of the spinal
                    balance by its synergy projection (option a endpoint).
  synergy_additive  synergy = clip(teacher synergy) AND spinal offset
                    still applied. I.e. cloning the teacher label while
                    the spinal layer stays always-on (double counting) --
                    what naive synergy-8 cloning would deploy as.
  blend50           joint offset = 0.5*spinal + 0.5*M@(clip(syn)-0.5),
                    implemented as synergy 0.5+0.5*(clip(syn)-0.5) plus
                    extra_q_offset 0.5*spinal_offset (option a midpoint).

The oracle reads the live spinal offset each tick, so results are an
upper bound for a learned inverse head under each semantics, not a
learned-model result. Chunked per (mode, trial) with a JSONL partial
file; resume skips finished keys.

Run: .venv-mujoco/bin/python scripts/oracle_fusion_eval.py \
         --out data/oracle_fusion_eval
Pilot: add --forces 75 --seeds 0 --out /tmp/oracle_pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.spinal_mapping import SYNERGY_MATRIX  # noqa: E402

DT = 0.002
PUSH_START_S = 1.0
PUSH_DURATION_S = 0.2
TRIAL_S = 6.0
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0),
              "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
ENVELOPE = {"+x": 75.0, "-x": 50.0, "+y": 75.0, "-y": 150.0}
PINV = np.linalg.pinv(SYNERGY_MATRIX)  # (8, 12)
MODES = ["spinal_only", "synergy_replace", "synergy_additive", "blend50"]
NEUTRAL = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8 + [0.0] * 3,
                   dtype=np.float32)


def teacher_synergy(offset: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + PINV @ np.asarray(offset, dtype=np.float64),
                   0.0, 1.0)


def mode_inputs(mode: str, offset: np.ndarray):
    """Return (action27, extra_q_offset or None) for one tick."""
    act = NEUTRAL.copy()
    if mode == "spinal_only":
        return act, offset
    syn = teacher_synergy(offset)
    if mode == "synergy_replace":
        act[0:8] = syn
        return act, None
    if mode == "synergy_additive":
        act[0:8] = syn
        return act, offset
    if mode == "blend50":
        act[0:8] = 0.5 + 0.5 * (syn - 0.5)
        return act, 0.5 * np.asarray(offset, dtype=np.float32)
    raise ValueError(mode)


def self_test() -> None:
    # Zero offset -> neutral synergy in every mode.
    for mode in MODES:
        act, _ = mode_inputs(mode, np.zeros(12))
        assert np.allclose(act[0:8], 0.5), mode
    # A synergy-space offset round-trips through the projection.
    dev = np.array([0.2, -0.1, 0.05, 0.0, 0.2, -0.1, 0.05, 0.0])
    off = SYNERGY_MATRIX @ dev
    assert np.allclose(teacher_synergy(off), 0.5 + dev, atol=1e-9)
    # blend50 joint offset = mean of spinal and projected offsets.
    act, extra = mode_inputs("blend50", off)
    joint = SYNERGY_MATRIX @ (act[0:8] - 0.5) + extra
    assert np.allclose(joint, off, atol=1e-6)  # proj == off here
    print("self-test OK")


def run_trial(mode: str, direction: str, force_n: float, seed: int) -> dict:
    from sim.g1_sim import G1Sim
    from sim.spinal_balance import SpinalBalance

    max_steps = int(TRIAL_S / DT)
    sim = G1Sim(seed=seed, max_steps=max_steps)
    sim.target_vx = 0.0
    balance = SpinalBalance()
    obs = sim.reset()
    prev_com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
    dx, dy = DIRECTIONS[direction]
    max_tilt, fallen, ticks = 0.0, False, 0
    for t in range(max_steps):
        ts = t * DT
        if PUSH_START_S <= ts < PUSH_START_S + PUSH_DURATION_S:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = [
                force_n * dx, force_n * dy, 0.0]
        else:
            sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
        com = sim.data.subtree_com[sim._pelvis_id][:2].copy()
        com_vel = (com - prev_com) / DT
        prev_com = com
        offsets = balance.offsets(com, com_vel)
        act, extra = mode_inputs(mode, offsets)
        obs, _r, done, info = sim.step(act, extra_q_offset=extra,
                                       cpg_scale=0.0)
        ticks = t + 1
        max_tilt = max(max_tilt, abs(float(obs[36])),
                       abs(float(obs[37])))
        if info["fallen"]:
            fallen = True
            break
        if done:
            break
    sim.data.xfrc_applied[sim._pelvis_id, 0:3] = 0.0
    return {"mode": mode, "direction": direction, "force_n": force_n,
            "seed": seed, "fallen": bool(fallen),
            "max_tilt_rad": round(float(max_tilt), 4), "ticks": ticks,
            "in_envelope": bool(force_n <= ENVELOPE[direction])}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        if not r:
            continue
        out[mode] = {
            "trials": len(r),
            "falls": sum(x["fallen"] for x in r),
            "falls_in_envelope": sum(
                x["fallen"] for x in r if x["in_envelope"]),
            "n_in_envelope": sum(x["in_envelope"] for x in r),
            "falls_out_envelope": sum(
                x["fallen"] for x in r if not x["in_envelope"]),
            "n_out_envelope": sum(not x["in_envelope"] for x in r),
            "max_tilt_median": round(float(np.median(
                [x["max_tilt_rad"] for x in r])), 4),
            "max_tilt_median_survivors": round(float(np.median(
                [x["max_tilt_rad"] for x in r if not x["fallen"]])), 4)
            if any(not x["fallen"] for x in r) else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/oracle_fusion_eval")
    ap.add_argument("--forces", type=float, nargs="+",
                    default=[25.0, 50.0, 75.0, 100.0, 150.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return

    out_prefix = ROOT / args.out if not args.out.startswith("/") \
        else Path(args.out)
    partial = out_prefix.with_suffix(".trials.jsonl")
    rows, done_keys = [], set()
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                done_keys.add((row["mode"], row["direction"],
                               row["force_n"], row["seed"]))
        print(f"resuming: {len(rows)} trials already done", flush=True)

    with partial.open("a") as fh:
        for mode in args.modes:
            for direction in DIRECTIONS:
                for force in args.forces:
                    for seed in args.seeds:
                        key = (mode, direction, force, seed)
                        if key in done_keys:
                            continue
                        row = run_trial(mode, direction, force, seed)
                        rows.append(row)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        print(f"{mode} {direction} {force:.0f}N seed{seed}: "
                              f"{'FALL' if row['fallen'] else 'ok'} "
                              f"tilt {row['max_tilt_rad']:.3f}", flush=True)

    summary = summarise(rows)
    out_prefix.with_suffix(".json").write_text(
        json.dumps({"summary": summary,
                    "grid": {"forces": args.forces, "seeds": args.seeds,
                             "directions": list(DIRECTIONS),
                             "push_s": PUSH_DURATION_S,
                             "trial_s": TRIAL_S}},
                   indent=2))
    lines = ["# Oracle 融合语义评估（逆向头标签选择前置）", "",
             "同影子评估推力网格（4 方向 × 25/50/75/100/150N × "
             "seed 0/1/2，0.2s 推力，6s trial，中性激励，CPG 关）。"
             "Oracle 每拍读实时脊髓偏移，是各融合语义下学得逆向头的"
             "上界，不是学得模型结果。", "",
             "| 模式 | 跌倒/60 | 包络内跌倒 | 包络外跌倒 | "
             "最大倾角中位 | 存活者倾角中位 |",
             "|---|---|---|---|---|---|"]
    for mode in MODES:
        if mode not in summary:
            continue
        s = summary[mode]
        lines.append(
            f"| {mode} | {s['falls']}/{s['trials']} | "
            f"{s['falls_in_envelope']}/{s['n_in_envelope']} | "
            f"{s['falls_out_envelope']}/{s['n_out_envelope']} | "
            f"{s['max_tilt_median']} | "
            f"{s['max_tilt_median_survivors']} |")
    lines += ["",
              "模式定义见 `scripts/oracle_fusion_eval.py` 头注："
              "spinal_only=当前基线（α=0）；synergy_replace=α=1 "
              "协同投影替代脊髓平衡；synergy_additive=克隆教师协同"
              "且脊髓常开（双重计数）；blend50=α=0.5 混合。"]
    out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print("ORACLE_FUSION_DONE")


if __name__ == "__main__":
    main()
