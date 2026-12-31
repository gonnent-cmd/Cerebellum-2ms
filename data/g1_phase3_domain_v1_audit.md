# Dataset audit — g1_phase3_domain_v1.npz

obs (341410, 89), action (341410, 27), next_state (341410, 39), 360 episodes, ep_len mean 948 min 321 max 1000, total 341410 ticks (682.8 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.004 m/s vs target mean +0.000 (target range +0.00..+0.00); 62.5% of ticks vx>0.
First-10-ticks vx mean +0.007 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.034..+0.033 m (foot-frame).
Foot Fz mean total 323 N, per-foot max 1533 N, p99 487 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.86 rad, |qdot| max 8.97 rad/s, |tau| max 139 N·m, accel z mean 9.65.
Episode ends: pitch>0.3 8, pitch<-0.3 46, |roll|>0.3 18, other/capped 306.
Action coverage (span/bounds): synergy 0.50..0.50, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 13300950/13300950 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
