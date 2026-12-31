# Dataset audit — g1_phase3_target_pilot3.npz

obs (17153, 89), action (17153, 27), next_state (17153, 39), 18 episodes, ep_len mean 953 min 781 max 1000, total 17153 ticks (34.3 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.007 m/s vs target mean +0.079 (target range -0.30..+0.50); 64.0% of ticks vx>0.
First-10-ticks vx mean +0.013 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.054..+0.125 m, y range -0.033..+0.031 m (foot-frame).
Foot Fz mean total 315 N, per-foot max 1451 N, p99 856 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.85 rad, |qdot| max 9.08 rad/s, |tau| max 122 N·m, accel z mean 9.54.
Episode ends: pitch>0.3 1, pitch<-0.3 5, |roll|>0.3 3, other/capped 12.
Action coverage (span/bounds): synergy 0.40..0.40, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.46, foot_place 0.17/0.17.
Target variation: vx std 0.269, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 668265/668265 values match.

Verdict: WARN: narrow action coverage min 0.00
