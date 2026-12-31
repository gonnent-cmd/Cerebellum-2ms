# Dataset audit — g1_phase3_initstate_v1.npz

obs (318827, 89), action (318827, 27), next_state (318827, 39), 360 episodes, ep_len mean 886 min 357 max 1000, total 318827 ticks (637.7 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.031 m/s vs target mean +0.000 (target range +0.00..+0.00); 56.2% of ticks vx>0.
First-10-ticks vx mean -0.009 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.034..+0.033 m (foot-frame).
Foot Fz mean total 308 N, per-foot max 2033 N, p99 901 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.77 rad, |qdot| max 10.42 rad/s, |tau| max 139 N·m, accel z mean 9.35.
Episode ends: pitch>0.3 51, pitch<-0.3 96, |roll|>0.3 24, other/capped 213.
Action coverage (span/bounds): synergy 0.50..0.50, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 12420213/12420213 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
