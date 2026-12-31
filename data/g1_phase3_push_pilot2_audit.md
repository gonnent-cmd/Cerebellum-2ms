# Dataset audit — g1_phase3_push_pilot2.npz

obs (45968, 89), action (45968, 27), next_state (45968, 39), 48 episodes, ep_len mean 958 min 603 max 1000, total 45968 ticks (91.9 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.010 m/s vs target mean +0.000 (target range +0.00..+0.00); 62.9% of ticks vx>0.
First-10-ticks vx mean +0.004 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.032..+0.033 m (foot-frame).
Foot Fz mean total 317 N, per-foot max 1604 N, p99 675 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.59 rad, |qdot| max 8.63 rad/s, |tau| max 139 N·m, accel z mean 9.57.
Episode ends: pitch>0.3 3, pitch<-0.3 6, |roll|>0.3 3, other/capped 39.
Action coverage (span/bounds): synergy 0.24..0.25, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 1790880/1790880 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
