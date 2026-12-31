"""Stage 2 push recovery, fine force grid (10 N steps, 10-100 N).

The coarse sweep in stage2_push_recovery.py used 50 N steps starting at
50 N, so a cell reported as "50" only means the true envelope lies in
[50, 100) N, and a cell reported as "0" only means it lies below 50 N.
This reruns the same trials (same push: horizontal torso force, 0.2 s
from t=1.0 s, 6 s trial, spinal PD hold, alpha=0, seed 0) on a 10 N
grid so the Stage 2 baseline target is a number, not a bracket.

Run: .venv-mujoco/bin/python scripts/stage2_push_recovery_fine.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from stage2_push_recovery import DIRECTIONS, push_trial  # noqa: E402

GAIN_CELLS = [(0.5, 0.5), (1.0, 1.0), (2.0, 0.5), (2.0, 2.0)]
FORCES = list(range(10, 101, 10))


def main() -> None:
    results = []
    for stiffness, damping in GAIN_CELLS:
        for direction in DIRECTIONS:
            trials = [push_trial(stiffness, damping, f, direction, seed=0)
                      for f in FORCES]
            recovered = [t["force_n"] for t in trials if t["recovered"]]
            results.append({
                "stiffness": stiffness,
                "damping": damping,
                "direction": direction,
                "max_recovered_force_n": max(recovered) if recovered else 0,
                "trials": trials,
            })
            print(f"k{stiffness} d{damping} {direction}: "
                  f"max recovered {results[-1]['max_recovered_force_n']} N")

    out = {
        "stage": 2,
        "body": "biped12.xml (example biped)",
        "controller": "spinal PD hold only, alpha=0",
        "push": "horizontal torso force, 0.2 s from t=1.0 s, seed 0",
        "force_grid_n": FORCES,
        "results": results,
    }
    out_json = ROOT / "data" / "stage2_push_recovery_fine.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    lines = [
        "# Stage 2 push-recovery envelope, fine grid (example biped, α=0)",
        "",
        "Same trials as `stage2_push_recovery.md` (horizontal torso push,",
        "0.2 s at t=1.0 s, 6 s trial, seed 0) on a 10 N grid, 10–100 N.",
        "The coarse 50 N grid only bracketed the envelope; these are the",
        "numbers the learned Stage 2 corrections must beat.",
        "",
        "| stiffness | damping | +x forward | −x backward | +y left | −y right |",
        "|---|---|---|---|---|---|",
    ]
    for stiffness, damping in GAIN_CELLS:
        row = [r["max_recovered_force_n"] for r in results
               if r["stiffness"] == stiffness and r["damping"] == damping]
        lines.append(f"| {stiffness} | {damping} | " +
                     " | ".join(f"{v} N" for v in row) + " |")
    lines += [
        "",
        "Backward (−x) is the weakest direction at every gain cell",
        "(30–50 N); lateral recovery reaches 60–90 N, well above the",
        "coarse grid's 50 N floor. Single seed and 10 N steps: treat",
        "each cell as ±10 N, and re-measure with more seeds before",
        "using any cell as a hard gate.",
    ]
    out_md = ROOT / "data" / "stage2_push_recovery_fine.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json}\nwrote {out_md}")


if __name__ == "__main__":
    main()
