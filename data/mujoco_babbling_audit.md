# MuJoCo babbling data audit — 2026-12-11

Source file: `data/mujoco_babbling.npz` (8.6 MB, collected 2026-12-10 23:23 local,
40 episodes, babbling policy, seed 0).
Audited 2026-12-11 with NumPy only (no torch in this environment).
All numbers below are computed from the file itself; episode boundaries were
recovered from joint-angle jumps (q jump > 0.2 rad), since the .npz stores
no episode lengths.

## What checks out

- Shapes exact: obs (16359, 89), action (16359, 27), next_state (16359, 39).
- No NaNs / non-finite values anywhere.
- Within-episode `next_state` is exactly consistent with the next obs
  (max diff 0.0 on the Fz fields; q/qdot fields likewise by construction).
- All actions inside their declared bounds.
- Target dims are constant, as reported: vx 0.5, vy 0, yaw 0, height 0.75
  (std 0.0 on all four); only the sin/cos gait-phase dims vary.

## Episodes and falls

- 40 episodes, lengths 373–469 ticks (0.75–0.94 s at 2 ms), mean 409.
  All 40 ended in a fall (none hit the 500-step cap).
- Every fall is the same mode: pitch hits the −0.6 rad threshold
  (end-of-episode pitch mean −0.596, 100% of episodes < −0.5).
  Roll stays small (−0.11…+0.07 rad). So the data teaches one failure
  mode, pitch-forward collapse — no roll falls, no recoveries.

## Finding 1 — the gait walks backwards (check before training)

- vx mean −0.48 m/s against a target of +0.5 m/s. Only 0.46% of ticks
  have vx > 0; 69% have vx < −0.3 m/s.
- It is not just the fall: vx averages −0.13 m/s over the first 10 ticks
  of each episode and −0.31 over the first 50, worsening to −1.07 over
  the last 50. Pitch is already −0.12 rad on average in the first 50 ticks.
- Likely cause: CPG phase / sign convention is flipped (or forward is −x
  in this model's frame). Either way, as collected, the data pairs
  "target +0.5" with "move −0.5". An inverse / behaviour-cloning model
  trained on this learns an inverted velocity mapping.
- Fix: confirm the sign against the MuJoCo model (which way the biped
  faces, which way +x points), flip the CPG/phase sign if needed, and
  re-collect. Do not train the inverse head for target-following on
  this file as-is; the forward head can still learn "this action →
  this fall", but it will inherit the same sign convention.

## Finding 2 — foot forces are heavy-tailed

- Total support force averages 330 N, matching the example body's
  ~34 kg mass (torso 18 kg + legs), so the scale is sane.
- But per-foot Fz reaches 1169 N (L) / 862 N (R); p99 is 677 N / 548 N —
  roughly 2× body weight. These are impact spikes at foot strike and
  during the fall, not a sensor bug.
- Consequence: the forward head's Fz/CoP targets (next_state dims 33–38)
  are spiky. Per-dimension z-score normalisation (already in
  `robot_control/data.py`) handles the scale, but expect large
  prediction errors concentrated on impact ticks; consider reporting
  forward RMSE with and without the top 1% of |Fz| ticks, or clipping
  Fz in the loss, so one spike does not dominate the health signal.

## Finding 3 — babbling explores only a narrow slice of the action space

| Group | Declared range | Observed range |
|---|---|---|
| synergy (8) | 0–1 | 0.26–0.77 |
| stiffness (8) | 0.5–2.0 | 0.93–1.44 |
| damping (8) | 0.5–2.0 | 0.78–1.31 |
| CPG phase (1) | ±0.05 | ±0.0076 |
| foot placement (2) | ±0.1 m | ±0.023 m |

Cause: the low-pass filter (0.92 × prev + 0.08 × target) plus small
target noise in `scripts/collect_mujoco_data.py`. The inverse model
will have to extrapolate outside this envelope for any real command.
Fix: widen the babbling targets / lower the filter coefficient for a
second collection round, and add teacher-policy episodes.

## Finding 4 — training windows cross episode boundaries (fix before training)

- `ControlDataset` (`robot_control/data.py`) slides windows of 64 ticks
  every 64 ticks over the concatenated array with no episode
  information. 39 of 255 windows (15%) straddle a reset, so the model
  sees a teleport from "fallen, pitch −0.6" to "standing, q ≈ 0" as if
  it were physics.
- Fix (small): save `episode_lengths` (or an `episode_id` per tick) in
  the .npz at collection time, and build windows per episode in
  `ControlDataset`. Until then, do not train on this file with the
  current dataset class.

## Verdict

Usable as a first forward-model dataset **after** fixes 1 and 4, and
with wider / varied-target collection for the inverse head. As it
stands it is good babbling data for "what leads to a pitch fall", and
not yet a dataset for target-following control:

1. Confirm/fix the vx sign, re-collect.
2. Store episode boundaries; make the dataset episode-aware.
3. Next collection round: vary the target (vx, height, yaw) and widen
   the action envelope; add teacher episodes for contrast.
