# Dataset audit — g1_phase3_curriculum_v1.npz

obs (393044, 89), action (393044, 27), next_state (393044, 39), 400 episodes, ep_len mean 983 min 428 max 1000, total 393044 ticks (786.1 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.004 m/s vs target mean +0.000 (target range +0.00..+0.00); 61.3% of ticks vx>0.
First-10-ticks vx mean +0.008 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.033..+0.033 m (foot-frame).
Foot Fz mean total 320 N, per-foot max 1591 N, p99 734 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.85 rad, |qdot| max 9.45 rad/s, |tau| max 139 N·m, accel z mean 9.65.
Episode ends: pitch>0.3 17, pitch<-0.3 30, |roll|>0.3 19, other/capped 353.
Action coverage (span/bounds): synergy 0.58..0.69, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 15313116/15313116 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
