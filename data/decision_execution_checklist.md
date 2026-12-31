# EXECUTED 2026-12-13 — all four decisions approved and implemented; see TRAINING_PLAN.md status.

# Decision-to-execution checklist — 2026-12-13

Purpose: when the four pending decisions are answered (action mapping
a/b/c, forward-head action conditioning, body-frame package incl. yaw,
example biped vs Unitree G1), execute in this order without re-deriving
the audits. Nothing here changes semantics before that answer.
Sources: `action_space_audit.md`, `mujoco_babbling_v2_forward_baseline.md`,
`obs_frame_audit.md`, `training_readiness_audit.md` (all in `data/`).

## Order of implementation (dependencies first)

1. **Body choice first** (example biped vs G1): it determines where
   re-collection happens. G1 legs-only keeps 89 in / 66 out, but the
   public Menagerie `unitree_g1` model is reported as 29 DOF
   (6/leg, 3 waist, 7/arm) by secondary sources, not the 23-DOF base
   assumed in the provisional 152/118 full-body estimate; waist/arms
   must be held by the spinal layer and their mass is part of the body
   the cerebellum learns. Before using any G1 torque number, pull the
   primary MJCF and check joint limits directly (a secondary source
   reports knee 139 N·m vs Unitree's stated 90/120 N·m — unverified).
2. **Action mapping** (a/b/c): option (a) full-rank anatomical synergy
   matrix + joint-group stiffness/damping keeps 89/66 and requires
   re-collecting babbling on the chosen body (free if G1). Do this
   before any re-collection; collecting first and fixing mapping after
   wastes the dataset, since v2's body only responds to 7 of 27 dims.
3. **Forward-head action conditioning**: condition the forward head on
   state + 27-dim actually-issued (post-α/veto) action; external I/O
   stays 89/66. Land together with burn-in loss masking (first 8–16
   ticks) or stateful truncated BPTT — both need a torch env to verify.
4. **Body-frame package**: rotate lin_vel and base_accel exactly
   (offline from stored rpy, no re-collection for existing data), do
   NOT rotate base_ang_vel (already body-frame), CoP via yaw-rotation
   approximation for v2 (exact foot-frame CoP unrecoverable offline),
   yaw zero vs keep per the answer. New collection stores foot-frame
   CoP directly with clip beyond the +0.14 m toe.

## Re-collection spec (whichever body/mapping branch)

- Scale up: v2 is 32,835 ticks = 65.7 s; collection measured cheap
  (~0.95 s for a 2-episode pilot incl. startup; 40 episodes ≈ 20 s,
  400 ≈ 3 min at v2 settings). Target hundreds of episodes, not 40.
- Vary per episode: main-brain target (vx/vy/yaw-rate/height), initial
  pose/velocity; add pushes in a later batch. Constant-target data
  cannot teach target response (normaliser std floors now prevent
  explosion, z 0.40 instead of +100000 for vx 0.5→0.6, but do not
  teach response).
- Keep episode_lengths; windows cut inside episodes only.
- Audit the new set before training: vx sign/mean vs target, action
  coverage per dim, fall-mode diversity (v2: 36/40 forward pitch),
  Fz tail (report top-1% impact ticks separately).

## Stage-1 training settings (once data exists)

- `inverse_loss_weight: 0` for babbling (inverse head otherwise mostly
  learns to copy the efference copy; copy-prev RMSE 0.056 vs mean
  0.103). Forward head is the Stage-1 product.
- Define training length in optimiser steps, not epochs: v2-scale data
  at full config is 403 non-overlapping windows = 7 steps/epoch.
  Stride 8 → 3,123 windows / 49 steps per epoch, but overlapping
  windows are correlated, not free data.
- α health signal: per-group prediction errors, excluding top-1% |Fz|
  ticks (contact terms stay hard: Fz ~0.32, CoP ~0.30 normalised RMSE
  in the linear baseline).
- Checkpoint selection by val forward RMSE (`*_best.pt`) is already
  wired; normalisers fit on train episodes only.

## Verification boundary (unchanged)

No torch in Muse's environment: code changes so far pass `py_compile`
plus NumPy audits only. Training, smoke test, and inference behaviour
still await a torch/GPU environment. Do not report any of the above as
trained or measured until that run exists.

## Deferred design question (not a fifth decision today)

Timeout/invalid ticks return the pure spinal baseline in one tick
while α has only decayed to ~0.94 — a hard action jump in tension with
"no hard switchover, α decays smoothly", unless intended as a safety
override, in which case the design draft should say so. Hidden state
also does not advance across a timeout gap. Raise only after the four
pending decisions are answered; do not bundle into today's ask.
