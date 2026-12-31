# Dataset audit — g1_phase3_push_pilot.npz

obs (21516, 89), action (21516, 27), next_state (21516, 39), 24 episodes, ep_len mean 896 min 596 max 1000, total 21516 ticks (43.0 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.009 m/s vs target mean +0.000 (target range +0.00..+0.00); 62.0% of ticks vx>0.
First-10-ticks vx mean +0.003 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.031..+0.033 m (foot-frame).
Foot Fz mean total 310 N, per-foot max 1813 N, p99 533 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.62 rad, |qdot| max 8.79 rad/s, |tau| max 139 N·m, accel z mean 9.28.
Episode ends: pitch>0.3 4, pitch<-0.3 5, |roll|>0.3 4, other/capped 15.
Action coverage (span/bounds): synergy 0.00..0.25, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 838188/838188 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
