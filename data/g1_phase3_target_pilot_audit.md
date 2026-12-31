# Dataset audit — g1_phase3_target_pilot.npz

obs (12682, 89), action (12682, 27), next_state (12682, 39), 18 episodes, ep_len mean 705 min 471 max 1000, total 12682 ticks (25.4 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.158 m/s vs target mean +0.068 (target range -0.30..+0.50); 55.2% of ticks vx>0.
First-10-ticks vx mean +0.013 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.032..+0.031 m (foot-frame).
Foot Fz mean total 284 N, per-foot max 1610 N, p99 984 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.72 rad, |qdot| max 9.58 rad/s, |tau| max 138 N·m, accel z mean 8.56.
Episode ends: pitch>0.3 4, pitch<-0.3 13, |roll|>0.3 2, other/capped 1.
Action coverage (span/bounds): synergy 0.13..0.13, stiffness 0.51..0.61, damping 0.49..0.55, cpg_phase 0.45, foot_place 0.65/0.63.
Target variation: vx std 0.271, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 493896/493896 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.13
