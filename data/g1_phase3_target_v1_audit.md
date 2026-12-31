# Dataset audit — g1_phase3_target_v1.npz

obs (344807, 89), action (344807, 27), next_state (344807, 39), 360 episodes, ep_len mean 958 min 597 max 1000, total 344807 ticks (689.6 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.006 m/s vs target mean +0.085 (target range -0.30..+0.50); 61.1% of ticks vx>0.
First-10-ticks vx mean +0.010 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.034..+0.033 m (foot-frame).
Foot Fz mean total 318 N, per-foot max 1664 N, p99 846 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.89 rad, |qdot| max 10.26 rad/s, |tau| max 139 N·m, accel z mean 9.57.
Episode ends: pitch>0.3 14, pitch<-0.3 74, |roll|>0.3 100, other/capped 272.
Action coverage (span/bounds): synergy 0.40..0.40, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.48, foot_place 0.20/0.22.
Target variation: vx std 0.266, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 13433433/13433433 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
