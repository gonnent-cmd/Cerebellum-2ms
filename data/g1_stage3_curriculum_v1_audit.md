# Dataset audit — g1_stage3_curriculum_v1.npz

obs (367636, 89), action (367636, 27), next_state (367636, 39), 400 episodes, ep_len mean 919 min 524 max 1000, total 367636 ticks (735.3 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.037 m/s vs target mean +0.000 (target range +0.00..+0.00); 58.3% of ticks vx>0.
First-10-ticks vx mean +0.007 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.034..+0.033 m (foot-frame).
Foot Fz mean total 316 N, per-foot max 1903 N, p99 768 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 1.09 rad, |qdot| max 10.13 rad/s, |tau| max 139 N·m, accel z mean 9.49.
Episode ends: pitch>0.3 21, pitch<-0.3 71, |roll|>0.3 134, other/capped 308.
Action coverage (span/bounds): synergy 1.00..1.00, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 14322204/14322204 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00

## Curriculum interpretation (2026-12-13)

Audit FAIL/WARN are expected for this dataset by design: it is
in-place motion (target vx = 0, mean vx -0.037 is drift, not a sign
error; first-10-ticks vx +0.007) and stiffness/damping/CPG/foot
placement are held constant so only synergy parts move. Valid for
forward-head training; inverse weight stays 0. Merge with babbling
data for full action coverage.

Fall rate per cell (25 episodes each, spinal balance on):
n=1: frac .25 4%, .5 0%, .75 20%, 1.0 24%
n=2: .25 4%, .5 20%, .75 28%, 1.0 60%
n=4: .25 8%, .5 28%, .75 72%, 1.0 88%
n=8: .25 8%, .5 52%, .75 84%, 1.0 92%

Curriculum frontier with spinal balance only: 1 part to ~50%
amplitude is safe, 2 parts to ~25-50%, all parts only ~25%.
Beyond that the learned cerebellar corrections (or stepping) must
carry balance — that gap is the Stage 3 training target.
