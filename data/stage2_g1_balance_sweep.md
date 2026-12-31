# Stage 2 spinal balance controller — G1 push-recovery optimisation

Date: 2026-12-13. Controller: `sim/spinal_balance.py` (capture-point
ankle strategy + hip strategy + forward-shifted CoM home), inside the
spinal layer, PD hold α=0, 0.2 s torso push, 6 s trial, fall =
|roll|/|pitch| > 0.6 rad or pelvis height < 0.45 m.

## Result (recovered force, N)

| controller | +x forward | −x backward | +y left | −y right |
|---|---|---|---|---|
| PD hold only (baseline) | 50 | 0 | 75 | 75 |
| + spinal balance (tuned) | **75** | **50** | 75 | **150** |

Weakest direction went 0 → 50 N; total envelope 200 → 350 N.
Undisturbed standing with the controller: 60 s, max tilt 0.041 rad
(the forward CoM shift leans slightly; PD-only max tilt 0.004 rad).

## What worked, what didn't (measured)

- Ankle strategy sign: the naive plantarflexion sign is positive
  feedback through the PD position target and topples the robot even
  undisturbed. Flipped sign stabilises; ankle gain 2.0 rad/m best.
- Ankle roll needs a much gentler gain (0.5) than pitch (2.0);
  roll gain ≥0.8 collapses the +y envelope.
- Hip strategy gain −3.0 (sign opposite first guess) helps mainly
  −y; hip pitch overflow rarely triggers before ankle saturation.
- CoM home +0.03 m forward is the single biggest backward-push win:
  heel-side support margin is only 0.058 m (Stage 1), toe margin
  0.122 m, so standing forward rebalances the margins. +0.05 m
  overshoots (forward envelope drops to 50).
- Crouch (knee flexion under capture-point error) measured harmful
  at gains 0.5–1.0; default 0.

## Limits

- Backward 50 N is still the ceiling without stepping; a capture
  step is Stage 4 territory (displacement), not Stage 2 static.
- Single seed, deterministic sim; gains need re-tuning per body
  (Stage 1 profile) and under sensor noise before real hardware.
- Controller uses true CoM position/velocity from the simulator;
  on hardware this comes from state estimation, adding lag.

Sweep script: `scripts/stage2_balance_sweep.py` (gain grids);
raw first sweep in `stage2_g1_balance_sweep.json`.
