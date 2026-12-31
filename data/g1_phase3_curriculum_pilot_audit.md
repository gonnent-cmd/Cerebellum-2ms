# Dataset audit — g1_phase3_curriculum_pilot.npz

obs (20000, 89), action (20000, 27), next_state (20000, 39), 20 episodes, ep_len mean 1000 min 1000 max 1000, total 20000 ticks (40.0 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.010 m/s vs target mean +0.000 (target range +0.00..+0.00); 60.7% of ticks vx>0.
First-10-ticks vx mean +0.015 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.051..+0.120 m, y range -0.030..+0.030 m (foot-frame).
Foot Fz mean total 324 N, per-foot max 1524 N, p99 635 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.24 rad, |qdot| max 8.10 rad/s, |tau| max 88 N·m, accel z mean 9.78.
Episode ends: pitch>0.3 0, pitch<-0.3 0, |roll|>0.3 0, other/capped 20.
Action coverage (span/bounds): synergy 0.28..0.53, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 779220/779220 values match.

Verdict: WARN: narrow action coverage min 0.00
