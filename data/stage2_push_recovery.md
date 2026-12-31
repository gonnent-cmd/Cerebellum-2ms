# Stage 2 push-recovery envelope (example biped, spinal PD hold, α=0)

Horizontal torso push for 0.2 s at t=1.0 s, trial 6 s. Recovered = no fall (|roll|/|pitch| ≤ 0.6 rad, torso ≥ 0.5 m).

| stiffness | damping | direction | max recovered force (N) |
|---|---|---|---|
| 0.5 | 0.5 | +x (forward) | 50 |
| 0.5 | 0.5 | -x (backward) | 0 |
| 0.5 | 0.5 | +y (left) | 50 |
| 0.5 | 0.5 | -y (right) | 50 |
| 1.0 | 1.0 | +x (forward) | 50 |
| 1.0 | 1.0 | -x (backward) | 0 |
| 1.0 | 1.0 | +y (left) | 50 |
| 1.0 | 1.0 | -y (right) | 50 |
| 2.0 | 0.5 | +x (forward) | 50 |
| 2.0 | 0.5 | -x (backward) | 50 |
| 2.0 | 0.5 | +y (left) | 50 |
| 2.0 | 0.5 | -y (right) | 50 |
| 2.0 | 2.0 | +x (forward) | 50 |
| 2.0 | 2.0 | -x (backward) | 50 |
| 2.0 | 2.0 | +y (left) | 50 |
| 2.0 | 2.0 | -y (right) | 50 |

Undisturbed standing stands 60 s at every gain cell (stage2_static_baseline.md); this push envelope is the discriminating Stage 2 baseline. Learned corrections must widen it, especially in the weakest direction.
