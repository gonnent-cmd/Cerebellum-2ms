# Dataset audit — g1_phase3_initstate_pilot2.npz

obs (32460, 89), action (32460, 27), next_state (32460, 39), 36 episodes, ep_len mean 902 min 485 max 1000, total 32460 ticks (64.9 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.029 m/s vs target mean +0.000 (target range +0.00..+0.00); 57.4% of ticks vx>0.
First-10-ticks vx mean -0.001 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.032..+0.033 m (foot-frame).
Foot Fz mean total 310 N, per-foot max 1542 N, p99 921 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.71 rad, |qdot| max 9.28 rad/s, |tau| max 139 N·m, accel z mean 9.45.
Episode ends: pitch>0.3 3, pitch<-0.3 8, |roll|>0.3 3, other/capped 25.
Action coverage (span/bounds): synergy 0.50..0.50, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 1264536/1264536 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
