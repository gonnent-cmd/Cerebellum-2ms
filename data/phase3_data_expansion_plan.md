# Phase 3 data expansion plan (user directive 2026-12-15)

User: all training in Muse's environment, slow is fine; data plentiful and reasonable.

## Current state at directive
- Phase 1 done: 5.7M mid model, 6 epochs merged v1 (674,976 ticks), best val_forward_rmse 0.4536 (epoch 2), plateau after epoch 2.
- Phase 2 running: merged v2 1,346,412 ticks, resume to epoch 12, epoch 5 step ~575/995 at 2026-12-15 15:15 CST.
- VM restarts roughly every 10 min; step-accurate resume every 5 steps; checkpoint corruption occurred once (366 steps lost, fsync+.bak fix applied by watchdog).

## Principle: reasonable > merely more
New data must add coverage the model has not seen, in stage order, each batch audited
(sign/direction, first ticks, force tails, episode boundaries, coverage) before training.
Do not train on superseded example-biped v1/v2. Keep 89/66 semantics unchanged.

## Phase 3 batches (after phase 2 completes; collect chunked/per-cell so restarts lose little)
1. Push-perturbation batch (Stage 2/3 bridge): standing + in-place motion with pushes
   varied in direction (8 compass), force (10-150 N), duration (0.1-0.3 s), timing;
   spinal balance on; labels saved. Teaches forward model recovery dynamics.
2. Initial-state randomization batch: joint pose offsets, CoM shift, initial velocity;
   babbling + curriculum motions from off-home starts.
3. Domain-randomization batch: per-episode friction, link mass scale, joint damping
   within plausible ranges; labels saved; audit force/torque tails per setting.
4. Curriculum refinement batch: finer amplitude/frequency grid near the fall frontier
   (n=2 at 25-50%, n=4/8 at 25%), asymmetric part combinations, phase offsets.
5. Target-diversity babbling batch: target vx including slow/backward/lateral targets
   within Stage 3 in-place limits (full displacement remains Stage 4).

Each batch: pilot small -> audit -> full collect -> audit -> merge as merged v3 with
episode-level held-out split preserved; keep a fixed v2 held-out set for like-for-like
comparison across phases.

## Training after data
- Continue 5.7M mid model on merged v3; compare val on fixed held-out set vs 0.4536.
- If plateau persists, grouped error analysis (contact Fz/CoP vs joint q/qdot/tau)
  before adding epochs; then try larger mid model (~12.8M benchmarked 6.72 s/step)
  slow-but-fine on CPU.

## LR-decay confound (checked 2026-12-17 morning, corrects the 08:49 attribution)
Phase 2 epoch 10 val_forward_rmse fell to 0.4192 from 0.4561 (epoch 7), but that
drop coincides with the WSD decay phase, so it cannot be credited to doubled
data alone. Config: decay_frac 0.20, lr_min_ratio 0.1; phase 2 total_steps =
995 steps/epoch x 12 epochs = 11,940, decay starts at step 9,552 (epoch 9
step 597). LR multiplier: epoch 6/7/8 = 1.000 throughout (stable phase, val
0.4564/0.4561), epoch 9: 1.000 -> 0.850, epoch 10: 0.850 -> 0.475 (val
0.4192), epoch 11: 0.475 -> 0.100. Epoch 8/9 val records are missing
(restart), so the exact onset is unobserved. Phase 1 likewise only has val
records for epochs 0-3, all in the stable phase (decay would have run epoch 4
step 400 to epoch 5 end); its "plateau at 0.4536" is a stable-LR plateau, not
evidence about the decayed model. Decision rules from this:
- Do not judge capacity/data-mix from stable-LR val values; compare only
  checkpoints at a similar point in the LR schedule (ideally end-of-decay).
- Continuing on merged v3 recomputes total_steps/step_offset in train.py, so
  LR will jump back up unless the schedule is set deliberately. Treat that as
  a warm restart for new data: expect val to worsen temporarily, and do not
  read that as the new data hurting. Plan the v3 epoch count so a full decay
  tail is included before any plateau/capacity conclusion or 12.8M switch.
- Full 100M: batch-64 OOM measured on 6 GB VM. Only attempt with small batch +
  gradient accumulation after a memory probe; do not promise it. Report honestly.
- Inverse head: only with teacher/DAgger-style labels, never babbling copy-efference.

## Reporting
Interim report at phase 2 completion (best checkpoint, grouped errors, alpha calibration
if feasible), then phase 3 collection/training continues under watchdog; final report
with like-for-like held-out comparison and restart/corruption disclosure.

## Resource rule (user, 2026-12-15)
If resources are insufficient, split into sequential steps/chunks: never run heavy
collection and training in parallel on this 1.5 CPU / 6 GB VM; per-cell collection,
per-epoch training, one batch at a time, each chunk checkpointed.

## Grouped-eval tooling (added 2026-12-16 afternoon)
`scripts/eval_grouped.py` now implements the promised phase-2-end analysis:
per-group RMSE + MSE share (q/qdot/rpy/ang/lin/Fz/CoP), persistence baseline
per group, RMSE excluding top-1% |Fz| impact ticks, and alpha err_scale
suggestion from non-contact per-window RMSE. Fixed-comparison rules: held-out
= every 5th episode of the given .npz (same split as training), normalisers
from the checkpoint (never refit), seq_len/stride from checkpoint config so
overall RMSE should reproduce the training log. Self-test (synthetic,
numpy-only) passed 2026-12-16; NOT yet run on real data -- run it only after
phase 2 completes, never alongside training on this VM:
`.venv-torch/bin/python scripts/eval_grouped.py --data data/g1_stage3_merged_v2.npz --ckpt checkpoints/g1_mid_stage3_v2_best.pt --out data/phase2_grouped_eval`

## Phase 2 completion + Phase 3 start (2026-12-17 11:04-11:20 CST watchdog)
- Phase 2 genuinely done: epoch 11 val_forward_rmse 0.3876 (epoch 10: 0.4192; epoch 8/9 val records missing, restart). End-of-WSD-decay value; NOT like-for-like vs phase-1 stable-LR 0.4536, nor vs babbling-only 0.2632 / ridge 0.314 (different val sets).
- Grouped eval done: data/phase2_grouped_eval.{json,md}. Overall 0.3876, persistence 0.9175, excl. top-1% Fz 0.3810. MSE share: qdot 27.8%, foot CoP 21.5%, foot Fz 19.0%, q 17.0%, ang_vel 7.0%, lin_vel 5.1%, rpy 2.5%. Contact (Fz+CoP) = 40.5% dominates -> data-mix (push/contact coverage) before ~12.8M model. Alpha: non-contact window RMSE p50 0.329, p90 0.432, p99 0.696; suggested err_scale 1.476 for median alpha 0.8 (checkpoint alpha 0.461).
- Phase 3 batch 1 collector: scripts/collect_phase3_push.py (8 dirs x force cells, spinal balance on, labels saved, per-cell partial resume). Pilot1 (25/75/125 N) fell 11/24 -> forces lowered to 20/45/80 N. Pilot2 (48 eps, 45,968 ticks) fell 11/48 (23%, frontier), audit FAIL/WARN expected by design (in-place vx~0, narrow action; forward-only, never inverse). Full collect launched 2026-12-17 via systemd unit g1-phase3-push: 25/cell = 600 eps, seed 20261219, out data/g1_phase3_push_v1.npz, log data/phase3_push_collect.log. Next watchdog: if unit inactive and file exists, audit it; if partial exists and unit inactive, relaunch same command (resumes per cell); then batches 2-5 likewise pilot->audit->full, merge v3, train with deliberate LR schedule incl. decay tail.

## Phase 3 batch 1 done + batch 2 started (2026-12-17 11:24-11:30 CST watchdog)
- Batch 1 push: unit found inactive at 21/24 cells (525 eps, partial kept);
  relaunched same command via systemd (seed 20261219), resumed and finished:
  data/g1_phase3_push_v1.npz 600 eps / 578,165 ticks, falls 98/600 (16.3%).
  Audit data/g1_phase3_push_v1_audit.md: WARN only (narrow action coverage,
  by design), no NaN/inf, yaw 0, next_state consistency 22,525,035/22,525,035,
  Fz p99 657 N / max 1719 N, vx mean +0.002 (in-place). Forward-only.
- Batch 2 initial-state: scripts/collect_phase3_initstate.py (pose offsets +
  CoM xy shift + pelvis velocity + leg qdot noise after reset, n_parts
  {1,2,4} frac {0.25,0.5}, spinal balance on, labels saved, per-cell partial).
  Pilot1 pose 0.05-0.15/vel 0-0.5 fell 12/18 -> lowered pose {0.02,0.04,0.06}
  x vel {0,0.15,0.3}. Pilot2 (36 eps, 32,460 ticks) fell 11/36 (31%),
  audit FAIL/WARN expected by design (in-place vx~0, narrow action;
  forward-only). Full collect launched 2026-12-17 via systemd unit
  g1-phase3-initstate: 40/cell = 360 eps, seed 20261221,
  out data/g1_phase3_initstate_v1.npz, log data/phase3_initstate_collect.log.
  Next watchdog: if unit inactive and file exists, audit it; if partial
  exists and unit inactive, relaunch same command (resumes per cell);
  then batches 3-5 likewise pilot->audit->full, merge v3, train with
  deliberate LR schedule incl. decay tail.

## Phase 3 batch 2 done + batch 3 started (2026-12-17 11:34 CST watchdog)
- Batch 2 initial-state: data/g1_phase3_initstate_v1.npz 360 eps / 318,827
  ticks, falls 130/360 (36%). Audit data/g1_phase3_initstate_v1_audit.md:
  FAIL/WARN expected by design (in-place vx mean -0.031, narrow action;
  forward-only, never inverse), no NaN/inf, yaw 0, next_state consistency
  12,420,213/12,420,213, Fz p99 901 N / max 2033 N.
- Batch 3 domain randomization: scripts/collect_phase3_domain.py
  (friction {0.5,1.0,1.5} x mass/inertia {0.85,1.0,1.15} cells, leg
  dof_damping U(0,2) per episode, defaults restored per episode, params
  in labels not obs, per-cell partial). Pilot (18 eps, 17,126 ticks)
  fell 4/18 (22%), audit expected FAIL/WARN by design, labels verified
  (total mass 28.34/33.34/38.34 kg by cell). Full collect launched via
  systemd unit g1-phase3-domain: 40/cell = 360 eps, seed 20261223,
  out data/g1_phase3_domain_v1.npz, log data/phase3_domain_collect.log.
  Next watchdog: audit when done / relaunch same command if partial;
  then batches 4-5 likewise, merge v3, train with decay tail.

## Phase 3 batch 3 done + batch 4 started (2026-12-17 11:44 CST watchdog)
- Batch 3 domain: unit inactive at 6/9 cells (240 eps partial);
  relaunched same command via systemd (seed 20261223), resumed and
  finished: data/g1_phase3_domain_v1.npz 360 eps / 341,410 ticks,
  falls 57/360 (15.8%; worst f0.5_m0.85 55%). Audit
  data/g1_phase3_domain_v1_audit.md: FAIL/WARN expected by design
  (in-place vx mean -0.004, narrow action; forward-only), no
  NaN/inf, yaw 0, next_state consistency 13,300,950/13,300,950,
  Fz p99 487 N / max 1533 N.
- Batch 4 curriculum refinement: scripts/collect_phase3_curriculum.py
  (cells n {2,3,4,6,8} x two frac tiers near/past frontier, odd
  asymmetric part counts, per-part amp jitter U(0.7,1.15), freq
  0.2-1.5 Hz, phase offsets, labels incl. parts bitmask).
  Pilot1 upper tier {0.5,0.35,0.3,0.25,0.25} fell 0/20 (too safe)
  -> upper tier raised {0.6,0.45,0.4,0.35,0.35}; pilot2 fell 1/20,
  non-fall tilt_max up to 0.27, audit expected FAIL/WARN by design.
  Full collect launched via systemd unit g1-phase3-curriculum:
  40/cell = 400 eps, seed 20261225,
  out data/g1_phase3_curriculum_v1.npz,
  log data/phase3_curriculum_collect.log.
  Next watchdog: audit when done / relaunch same command if partial;
  then batch 5 target diversity, merge v3, train with decay tail.

## Phase 3 batch 4 done + batch 5 started (2026-12-17 11:54 CST watchdog)
- Batch 4 curriculum: unit inactive at 4/10 cells (160 eps partial);
  relaunched same command via systemd (seed 20261225), resumed and
  finished: data/g1_phase3_curriculum_v1.npz 400 eps / 393,044 ticks,
  falls 40/400 (10%). Audit data/g1_phase3_curriculum_v1_audit.md:
  FAIL/WARN expected by design (in-place vx mean -0.004, narrow
  action; forward-only), no NaN/inf, yaw 0, next_state consistency
  15,313,116/15,313,116, Fz p99 734 N / max 1591 N.
- Batch 5 target diversity: scripts/collect_phase3_target.py
  (target_vx {-0.3,-0.15,0,0.15,0.3,0.5} cells; lateral vy not
  encodable in 89-dim obs, not faked). Pilot1 full babbling gains
  fell 17/18, achieved vx negative all cells -> fixed gains +
  sinusoidal synergy; pilot2 fell 5/18 but forward achieved vx ~0
  (balance holds CoM home); pilot3 adds spinal CoM-home lean
  0.033+0.1*target_vx: fell 5/18, achieved vx sign mostly matches
  target within in-place limits, audit WARN only. Full collect
  launched via systemd unit g1-phase3-target: 60/cell = 360 eps,
  seed 20261227, out data/g1_phase3_target_v1.npz,
  log data/phase3_target_collect.log.
  Next watchdog: audit when done / relaunch same command if partial;
  then merge v3 (fixed held-out), train warm-restart with decay tail.

## Phase 3 batch 5 done + merged v3 + v3 training started (2026-12-17 ~12:05 CST watchdog)
- Batch 5 target: data/g1_phase3_target_v1.npz 360 eps / 344,807
  ticks, falls 107/360 (29.7%; vx=-0.30 cell 63%, backward frontier),
  achieved vx sign/monotonic vs target in all cells. Audit
  data/g1_phase3_target_v1_audit.md: FAIL/WARN expected by design
  (in-place, narrow action; forward-only), no NaN/inf, yaw 0,
  next_state 13,433,433/13,433,433, Fz p99 846 N / max 1664 N.
- Merged v3: scripts/merge_phase3_v3.py -> data/g1_stage3_merged_v3.npz
  3,680 eps / 3,322,665 ticks (v2 1,346,412 + push 578,165 +
  initstate 318,827 + domain 341,410 + curriculum 393,044 + target
  344,807), uncompressed for memmap. Audit
  data/g1_stage3_merged_v3_audit.md: NO blocking defect; target vx
  std 0.204, action coverage synergy 1.00, next_state
  129,440,415/129,440,415.
- V3 training: train.py gained --warm-restart (model weights only,
  fresh optimisers/schedule; mutually exclusive with --resume).
  Config configs/g1_mid_stage3_v3.yaml: 4 epochs, peak lr 0.0005
  (halved), decay_frac 0.25 (full final-epoch decay tail),
  normalisers refit on v3 train split. Launched via systemd unit
  g1-training-v3: --warm-restart checkpoints/g1_mid_stage3_v2_best.pt
  --out checkpoints/g1_mid_stage3_v3.pt, log
  data/g1_mid_stage3_v3_train.log. Verified advancing: train
  2,653,718 ticks/2,944 eps, held out 668,947/736, windows
  78,986/19,926, 2,469 steps/epoch, 9,876 total, epoch0 step5
  running_loss 0.173 (new mix + refit normalisers; expect temporary
  worsening vs 0.3876, do not read as data hurting).
  Next watchdog: if unit inactive and v3 ckpt exists, relaunch with
  --resume checkpoints/g1_mid_stage3_v3.pt (NOT warm-restart again);
  at finish, grouped eval on merged v2 (like-for-like vs 0.3876)
  and on v3, then decide ~12.8M model. 100M only after memory probe.

## Correction 2026-12-17 afternoon: v3 vs 0.3876 is not same-calibre without conversion

eval_grouped.py scores in the checkpoint's own normaliser space. v3 normalisers were refit on v3 train; v3 next_state std averages 0.821x the v2 std (median 0.806; q 0.801, qdot 0.781, attitude 0.787, angvel 0.754, linvel 0.886, Fz 0.838, CoP 1.013; yaw dim floored in both). A naive v3 grouped RMSE on the v2 held-out set is therefore inflated ~22% relative to the 0.3876 scale at identical physical error. Convert per dimension before comparing: multiply each dim's normalised MSE by (v3_std/v2_std)^2 using data/g1_stage3_merged_v{2,3}.npz.stats.json, then aggregate. Report naive and v2-scale numbers; base the ~12.8M decision on the converted scale. This corrects the 2026-12-17 12:05 message's "same-calibre direct comparison" wording; correction to be stated in the completion report (not sent separately, user already received four messages that day).

## Watchdog 2026-12-17 14:01-14:35 CST: bf16 Muon stall fixed
- Relaunched v3 via g1-phase3-train (Restart=on-failure, RestartSec=5)
  --resume at epoch0 step910; no step advance in 18 min (698 MHz CPU,
  main thread single-core saturated, checkpoint stale).
- Cause: Muon Newton-Schulz bf16 matmul is CPU slow-emulation
  (1024x256 triple product bf16 1.49s vs fp32 0.20s measured).
  Fix in robot_control/train.py: NS bf16 only on CUDA, fp32 on CPU.
- Relaunch form: OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u
  -m robot_control.train --config configs/g1_mid_stage3_v3.yaml
  --data data/g1_stage3_merged_v3.npz
  --resume checkpoints/g1_mid_stage3_v3.pt
  --out checkpoints/g1_mid_stage3_v3.pt >> log. Verified
  step 910->930, ~15 steps/min, loss ~0.18. Use this form on resume.

## Evening 2026-12-17: conversion implemented in eval_grouped.py (not just planned)
- scripts/eval_grouped.py gained --reference-stats <stats.json>: reports
  naive (checkpoint-scale) AND per-dimension converted results
  (model / excl-top1%Fz / persistence / alpha) in JSON + md, under
  result["reference_scale"]. Ratio uses the CHECKPOINT's next_std over
  the reference std (exact scoring scale), not v3 stats.json.
  Self-test extended (uniform-ratio scaling, share invariance,
  identity, single-dim quadrupling) and passing 2026-12-17 evening;
  full eval NOT run (would steal training CPU).
- Final v3 eval command (serial, after epoch 3 done):
  .venv-torch/bin/python scripts/eval_grouped.py --data data/g1_stage3_merged_v2.npz --ckpt <v3 best ckpt> --reference-stats data/g1_stage3_merged_v2.npz.stats.json --out data/phase3_grouped_eval
  Compare reference_scale.model.overall_rmse vs 0.3876; report naive too.
  Do NOT hand-convert group RMSEs with an average ratio (approximate).
- Note: 17:37 CST message already sent the calibre correction to the
  user (epoch 0 val 0.4111, epoch 1 in progress); do not re-send it.
  Epoch 1 step ~1700/2469 at 19:2x CST, loss ~0.165, advancing.

## V3 (5.7M) COMPLETE + grouped eval + 12.8M started (2026-12-18 ~04:01-04:15 CST watchdog)
- V3 training finished epoch 3: val_forward_rmse 0.3546 (v3 scale;
  epochs 0-3: 0.4111/0.4009/0.3942/0.3546, decay tail in epoch 3).
  Best ckpt checkpoints/g1_mid_stage3_v3_best.pt. Do NOT resume v3.
- Grouped eval on merged v2 held-out (data/phase3_grouped_eval.{json,md},
  --reference-stats v2 stats): naive 0.4229 (v3 normaliser scale),
  converted per-dimension to v2 scale 0.3559 vs v2 best 0.3876
  (-8.2%); excl. top-1% Fz converted 0.3490 (was 0.3810);
  persistence 0.9175. This states the 2026-12-17 correction: naive
  is NOT same-calibre, converted is the comparable number.
- Converted group RMSE / MSE share: qdot 0.3273/26.0%, CoP
  0.5428/23.9%, Fz 0.7260/21.3%, q 0.2495/15.1%, ang 0.3125/5.9%,
  lin 0.2946/5.3%, rpy 0.2010/2.5%. Contact Fz+CoP = 45.2% share
  (was 40.5%) and improved least absolutely (Fz -2.6%, CoP -3.3%
  vs q -13.5%, qdot -11.2%) despite Phase 3 contact-heavy data.
  Alpha err_scale suggestion (reference scale) 1.328 (was 1.476).
- Decision (autonomous, per plan sequence data-first-then-capacity):
  test ~12.8M capacity before more same-kind data. Config
  configs/g1_mid12_stage3_v3.yaml: d384/mlp1536/state192/6 layers
  = 12,802,242 params, from scratch on merged v3, 6 epochs x
  2,469 steps, peak lr 0.001, decay_frac 0.25, forward-only.
  Launched 2026-12-18 via systemd unit g1-mid12-train
  (Restart=on-failure, RestartSec=5, system scope; user bus
  unavailable), log data/g1_mid12_stage3_v3_train.log, ckpt
  checkpoints/g1_mid12_stage3_v3.pt. Verified epoch0 step10,
  loss 0.909->0.826, RSS ~3.1 GB, early rate ~14 s/step incl.
  5-step checkpoint saves (pure ~2.4 d for 6 epochs at that rate,
  plus restart dead time; re-measure, do not promise).
- NEXT WATCHDOG: watch g1-mid12-train / mid12 log, NOT v3. If
  inactive/incomplete, relaunch same form with
  --resume checkpoints/g1_mid12_stage3_v3.pt (config
  configs/g1_mid12_stage3_v3.yaml, data merged v3, out same ckpt).
  At epoch 5 done: grouped eval on merged v2 with
  --reference-stats v2 stats, compare converted vs 0.3559, then
  decide contact-targeted data vs further scale. 100M only after
  small-batch memory probe.

## 12.8M epoch 0 val lost + subset-val fix (2026-12-18 evening)
- Epoch 0 finished training (step 2465/2469 logged, epoch-complete
  checkpoint saved) but a restart during full evaluate() (19,926
  windows / 623 batches) lost epoch 0's val metric; resume went
  straight to epoch 1, so no g1_mid12_stage3_v3_best.pt exists yet.
  Training itself unharmed: epoch 1 step 360/2469 at ~19:15 CST,
  running_loss ~0.219.
- Fix applied to robot_control/train.py + mid12 config
  (training.val_max_windows: 2048): epoch-end validation now runs
  on a fixed evenly-spaced 2,048-window subset (64 batches, same
  subset every epoch, metrics record val_windows). Takes effect on
  next relaunch; running process not interrupted. Within-run val
  comparisons remain valid; capacity conclusion still uses full
  grouped eval on merged v2 held-out vs 0.3559, never this subset
  number vs earlier full-val numbers. py_compile + subset index
  check (2,048 unique, spans 0..19925) passed; not yet exercised
  in a live epoch-end.
- User already received 2 unasked messages 2026-12-18 (morning v3
  result; afternoon closed-loop plan + pending choice). Do not
  send a third routine progress note tonight; fold this into the
  next milestone/morning report if still relevant.
