# Dataset audit — g1_phase3_initstate_pilot.npz

obs (13050, 89), action (13050, 27), next_state (13050, 39), 18 episodes, ep_len mean 725 min 360 max 1000, total 13050 ticks (26.1 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.017 m/s vs target mean +0.000 (target range +0.00..+0.00); 55.3% of ticks vx>0.
First-10-ticks vx mean -0.036 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.034..+0.031 m (foot-frame).
Foot Fz mean total 297 N, per-foot max 1581 N, p99 944 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.72 rad, |qdot| max 10.43 rad/s, |tau| max 139 N·m, accel z mean 8.96.
Episode ends: pitch>0.3 5, pitch<-0.3 6, |roll|>0.3 1, other/capped 7.
Action coverage (span/bounds): synergy 0.43..0.50, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 508248/508248 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
