# Dataset audit — g1_phase3_curriculum_pilot2.npz

obs (19491, 89), action (19491, 27), next_state (19491, 39), 20 episodes, ep_len mean 975 min 491 max 1000, total 19491 ticks (39.0 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.007 m/s vs target mean +0.000 (target range +0.00..+0.00); 60.1% of ticks vx>0.
First-10-ticks vx mean +0.015 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.054..+0.120 m, y range -0.030..+0.031 m (foot-frame).
Foot Fz mean total 322 N, per-foot max 1228 N, p99 616 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.54 rad, |qdot| max 8.39 rad/s, |tau| max 92 N·m, accel z mean 9.72.
Episode ends: pitch>0.3 0, pitch<-0.3 1, |roll|>0.3 1, other/capped 19.
Action coverage (span/bounds): synergy 0.37..0.63, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 759369/759369 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
