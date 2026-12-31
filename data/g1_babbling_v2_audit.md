# Dataset audit — g1_babbling_v2.npz

obs (303102, 89), action (303102, 27), next_state (303102, 39), 400 episodes, ep_len mean 758 min 348 max 1000, total 303102 ticks (606.2 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.090 m/s vs target mean +0.418 (target range +0.00..+0.80); 75.2% of ticks vx>0.
First-10-ticks vx mean -0.013 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.053..+0.123 m, y range -0.034..+0.034 m (foot-frame).
Foot Fz mean total 318 N, per-foot max 1667 N, p99 980 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.86 rad, |qdot| max 14.22 rad/s, |tau| max 139 N·m, accel z mean 9.33.
Episode ends: pitch>0.3 82, pitch<-0.3 129, |roll|>0.3 206, other/capped 189.
Action coverage (span/bounds): synergy 0.73..0.79, stiffness 0.61..0.64, damping 0.60..0.64, cpg_phase 0.64, foot_place 0.78/0.76.
Target variation: vx std 0.222, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 11805378/11805378 values match.

Verdict: no blocking defect found by these checks; forward-head Stage-3 training may proceed once a torch environment exists (inverse weight 0 on babbling).
