# Dataset audit — g1_phase3_target_pilot2.npz

obs (17092, 89), action (17092, 27), next_state (17092, 39), 18 episodes, ep_len mean 950 min 567 max 1000, total 17092 ticks (34.2 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.034 m/s vs target mean +0.098 (target range -0.30..+0.50); 58.8% of ticks vx>0.
First-10-ticks vx mean +0.012 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.121 m, y range -0.031..+0.031 m (foot-frame).
Foot Fz mean total 318 N, per-foot max 1563 N, p99 860 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.77 rad, |qdot| max 8.97 rad/s, |tau| max 119 N·m, accel z mean 9.60.
Episode ends: pitch>0.3 0, pitch<-0.3 6, |roll|>0.3 6, other/capped 12.
Action coverage (span/bounds): synergy 0.29..0.40, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.46, foot_place 0.18/0.17.
Target variation: vx std 0.266, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 665886/665886 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
