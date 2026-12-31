# Dataset audit — g1_phase3_push_v1.npz

obs (578165, 89), action (578165, 27), next_state (578165, 39), 600 episodes, ep_len mean 964 min 410 max 1000, total 578165 ticks (1156.3 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.002 m/s vs target mean +0.000 (target range +0.00..+0.00); 62.6% of ticks vx>0.
First-10-ticks vx mean +0.008 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.035..+0.033 m (foot-frame).
Foot Fz mean total 318 N, per-foot max 1719 N, p99 657 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.66 rad, |qdot| max 9.44 rad/s, |tau| max 139 N·m, accel z mean 9.59.
Episode ends: pitch>0.3 47, pitch<-0.3 60, |roll|>0.3 21, other/capped 493.
Action coverage (span/bounds): synergy 0.25..0.25, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 22525035/22525035 values match.

Verdict: WARN: narrow action coverage min 0.00
