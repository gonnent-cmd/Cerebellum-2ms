# Stage 2 static-posture baseline (example biped, spinal PD hold, α=0)

Grid: stiffness × damping in {0.5, 1.0, 1.5, 2.0}, 3 seeds each, cap 60 s. Fall = |roll| or |pitch| > 0.6 rad or torso < 0.5 m.

| stiffness | damping | mean stood (s) | min stood (s) |
|---|---|---|---|
| 0.5 | 0.5 | 60.0 | 60.0 |
| 0.5 | 1.0 | 60.0 | 60.0 |
| 0.5 | 1.5 | 60.0 | 60.0 |
| 0.5 | 2.0 | 60.0 | 60.0 |
| 1.0 | 0.5 | 60.0 | 60.0 |
| 1.0 | 1.0 | 60.0 | 60.0 |
| 1.0 | 1.5 | 60.0 | 60.0 |
| 1.0 | 2.0 | 60.0 | 60.0 |
| 1.5 | 0.5 | 60.0 | 60.0 |
| 1.5 | 1.0 | 60.0 | 60.0 |
| 1.5 | 1.5 | 60.0 | 60.0 |
| 1.5 | 2.0 | 60.0 | 60.0 |
| 2.0 | 0.5 | 60.0 | 60.0 |
| 2.0 | 1.0 | 60.0 | 60.0 |
| 2.0 | 1.5 | 60.0 | 60.0 |
| 2.0 | 2.0 | 60.0 | 60.0 |

Best cell: stiffness 0.5, damping 0.5 (mean 60.0 s, min 60.0 s).

This is the α=0 spinal baseline. Stage 2 completes when the learned corrections hold a stable static posture to the agreed gate (proposed: 60 s, roll/pitch RMS < 0.02 rad, CoM margin > 0 throughout, then the same under small pushes) — not when this baseline happens to stand.
