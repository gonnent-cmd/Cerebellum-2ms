# CoM-augmented middle model (com_v1) — design + pre-registered criteria

Date: 2026-12-29. User decision: add centre-of-mass parameters to the
middle-layer training input, recollect data, retrain the forward model.
Old data/checkpoints retained untouched; all new artefacts carry
`com_v1`. Reserved seeds 400-419 (final) and 500-511 (v6 selection)
are not touched. Residual theta / v6 is out of scope.

## Interface change (append-only, old indices unchanged)

Input 89 -> 96, new slice `com` at obs[89:96]:
  [0:2] CoM xy relative to support centre, yaw-aligned frame (m)
  [2]   CoM height above ground plane z=0 (m)
  [3:5] CoM velocity xy, yaw-aligned frame (m/s), analytic
        (mj_subtreeVel / subtree_linvel of pelvis subtree = whole body)
  [5:7] capture-point offset from support centre, yaw-aligned (m):
        com_rel + com_vel_yaw / omega, omega = sqrt(9.81 / 0.692)
        (same COM_HEIGHT as sim/spinal_balance.py)

Support centre = midpoint of the two foot-body (ankle_roll link)
origins projected to xy. Defined identically in double support,
single support and airborne (no contact weighting, hence no jumps
when contact toggles; it moves only as the feet move). Yaw-aligned
frame: world xy rotated by -pelvis yaw, so the features are
heading-invariant like the rest of the obs (yaw zeroed). Sign:
com_x > 0 = CoM ahead of support centre (toward toes/forward),
com_y > 0 = CoM to the body's left.

Forward head 39 -> 44, new slice `com_next` at next_state[39:44]:
  [com_rel_x, com_rel_y, com_height, com_vel_x, com_vel_y] next tick
  (capture offset is a deterministic function of these, not predicted).
Inverse head unchanged (27). Total output 66 -> 71.

Versioning: G1Sim/MuJoCoBipedSim gain `obs_version` (1 = legacy 89,
default; 2 = 96 with CoM). Collectors gain `--com-v1`. Model dims
come from config as before; INPUT_SLICES/FORWARD_SLICES document both
(the com slices only exist when input_dim=96/forward_dim=44).
Inference accepts obs shape matching model.input_dim and builds the
forward-index map for 39 or 44. Old checkpoints load exactly as before.

## Data: same collectors, same seeds, append-only features

Recollect the merged-v3 composition with identical collector code
paths and seeds (babbling v1/v2, curriculum v1/v2, phase3 push /
initstate / domain / curriculum / target), only `--com-v1` added.
CoM features are read-only w.r.t. dynamics, so trajectories should
reproduce the old files tick-for-tick on the shared 89/39 dims;
the audit verifies this per source (max abs diff on shared dims and
episode lengths). Any source that does not reproduce is reported as
a confound, not silently accepted. Pilot first (small episode counts
per collector family), audit signs/frames/coverage, then full.

## Training protocol

Transplant, not from-scratch: initialise from
checkpoints/g1_mid_stage3_v3_best.pt — trunk, inverse head, old
input-projection columns and old forward-head rows copied; new
input columns zero-initialised (initial function on old dims is
identical), new forward rows small-random. Rationale: the product
goal is a CoM-aware model at least as good as v3; from-scratch at
equal steps would confound the comparison with v3's cumulative
phase1+2+3 training, and equal-cumulative from-scratch is ~3x the
compute for no product benefit. This is recorded as a confound:
com_v1 inherits v3 training, so gains cannot be attributed to CoM
features alone vs extra epochs on (near-)identical data.

Schedule identical to v3 phase: config copy with input_dim 96 /
forward_dim 44 only; batch 32, seq 64, stride 32, lr 0.0005,
warmup 0.03, decay_frac 0.25, epochs 4, muon_adamw, forward-only.
Normalisers refit on com_v1 train split (every-5th-episode held-out,
same split rule). Explicit --data; systemd system-scope unit with
Restart=on-failure; watchdog cron with terminal condition.

## Pre-registered comparison (locked before training)

Eval: grouped eval on the com_v1 merged-v2-equivalent held-out
(every 5th episode), checkpoint normalisers, per-dimension
conversion to the merged-v2 reference scale
(data/g1_stage3_merged_v2.npz.stats.json) exactly as phase3 eval.
Primary metric: converted RMSE on the COMMON 39 forward dims only,
vs v3's 0.3559. New CoM dims reported separately (converted where a
reference exists — none does, so naive normalised + physical RMSE).
Contact (Fz+CoP) MSE share on common dims vs v3's 45.2%.

Verdict rules:
- com_v1 is adopted as the new mainline input contract if common-39
  converted RMSE <= 0.3559 (no regression) — the CoM features are
  user-directed structure, adoption does not require a gain, but a
  regression > 2% relative (> 0.3630) blocks adoption and triggers
  diagnosis before any residual/v6 work on the new contract.
- Contact share and CoM-dim errors are reported regardless; no
  post-hoc metric shopping.
Confounds stated in the report: transplant inheritance, extra
epochs, recollection identity check result, normaliser refit
(handled by conversion), held-out episodes are the same episodes
as v3's eval only if recollection reproduces trajectories.

## Addendum 2026-12-29 (user: CoM must cope with state change)

Three perturbation batches added (scripts/collect_com_perturb.py,
30 eps/cell x 12 cells = 360 eps each, obs_version=2):
- mass: torso payload {0,3,6,10} kg x x-offset {-0.12,0,0.12} m +
  per-episode segment mass jitter U(0.7,1.3).
- passive: sustained pelvis force 4 dirs x {25,50,75} N, 0.8-2.0 s,
  constant/sine, random start (drag-like; phase3 push already covers
  short pushes).
- missing: mid-episode abrupt event tick U(200,600): foot loss
  (mass x0.01 + contact geoms off; support centre = remaining foot),
  shank loss, arm loss, knee/hip torque loss, ankle lock; L/R.
Pilot audit data/com_v1_pilot_audit.md PASS: signs/frame/capture
identity exact, next-com consistency 100%, babbling seed-0 shared
dims reproduce old v1 exactly (max diff 0), foot-loss com_y jump
~0.11 m at event, CoM ranges wide in all families.
No com-confidence dimension added: there is no estimator yet, a
constant/fake confidence would teach nothing; reserved for the
estimator work below. Total dataset ~4760 eps; steps/epoch grows vs
v3 (recorded confound; epochs/schedule shape unchanged).

Stratified eval (locked): per-source held-out (every 5th episode of
each source file) grouped into normal (babbling+curriculum+target+
initstate), passive (phase3 push + passive), mass (domain + mass),
missing (missing batch). Report common-39 converted RMSE and CoM-dim
physical RMSE per stratum; merged number never replaces strata.
Missing-stratum degradation, if present, is reported as-is.

Real-body caveat: sim CoM is ground truth. On hardware, after part
loss, an estimator assuming the intact body would compute a
systematically wrong CoM. This round trains coping with true CoM;
online mass/CoM identification + estimator uncertainty input is a
follow-up, not solved here.

## Addendum 2 2026-12-29 (posture family + Muse78 missing-eval items)

Target expansion: input 96 -> 99, obs[96:99] = desired CoM xy
(cortex feedforward) + support mode (0 double/+1 left/-1 right).
Reason: height+phase cannot distinguish single-leg L/R, sit vs
squat, or injured-side postures; the cortex must be able to state
the intended CoM/support so the model anticipates it, then closes
the loop on measured CoM. Sources collected before this change
(96-dim) are padded at merge with desired-com home (0.033,0) +
double support, which was their true target; recorded here.
Posture batch (scripts/collect_com_posture.py, 12 cells x 30):
stand_h70/h60, squat, sit_approx (no chair contact, approximation
only), lean fwd/back/side, single L/R, injured L/R, and a
transition cell interpolating stand->squat->single->stand.
Scope boundary: running/single-leg hopping = Stage 4, handstand
walking needs upper-body control; neither covered nor claimed.
Model side (using CoM) vs estimator side (finding CoM) are distinct;
posture-conditioned CoM priors are the recorded interface for the
future estimator.

Muse78 suggestions adopted into eval (unverified, design reference):
missing-transition window error spike + alpha deficit reported
separately; missing strata by part x side x event timing (worst
cell); estimator-bias injection curve (bias obs CoM dims by
0.01/0.02/0.05/0.10 m, report degradation — true CoM is the biggest
leak); result-side metrics (post-event survival, recovery time,
torque saturation share); mass-vs-missing same-CoM-offset paired
comparison reported descriptively. Implemented in
scripts/eval_com_v1_extra.py, run after grouped eval.

## Addendum 3 2026-12-29 (upper body now; acceptance protocol)
User: release upper body now, do not wait for next round. com_v1
legs-only training (started, 4 epochs) runs to completion as trunk
baseline / transplant source; whole-body design proceeds in
parallel on paper/code only (heavy work serial). Final acceptance:
each item 100 trials, >=90% success = pass; protected-object damage
= hard fail regardless of rate; if repeated optimisation still
fails an item, report to user explicitly instead of tuning forever.
Design: data/wholebody_design.md.
