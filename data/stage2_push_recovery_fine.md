# Stage 2 push-recovery envelope, fine grid (example biped, α=0)

Same trials as `stage2_push_recovery.md` (horizontal torso push,
0.2 s at t=1.0 s, 6 s trial, seed 0) on a 10 N grid, 10–100 N.
The coarse 50 N grid only bracketed the envelope; these are the
numbers the learned Stage 2 corrections must beat.

| stiffness | damping | +x forward | −x backward | +y left | −y right |
|---|---|---|---|---|---|
| 0.5 | 0.5 | 50 N | 30 N | 70 N | 60 N |
| 1.0 | 1.0 | 60 N | 40 N | 70 N | 80 N |
| 2.0 | 0.5 | 60 N | 50 N | 70 N | 90 N |
| 2.0 | 2.0 | 60 N | 50 N | 80 N | 90 N |

Backward (−x) is the weakest direction at every gain cell
(30–50 N); lateral recovery reaches 60–90 N, well above the
coarse grid's 50 N floor. Single seed and 10 N steps: treat
each cell as ±10 N, and re-measure with more seeds before
using any cell as a hard gate.
