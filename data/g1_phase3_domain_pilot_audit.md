# Dataset audit — g1_phase3_domain_pilot.npz

obs (17126, 89), action (17126, 27), next_state (17126, 39), 18 episodes, ep_len mean 951 min 680 max 1000, total 17126 ticks (34.3 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean -0.008 m/s vs target mean +0.000 (target range +0.00..+0.00); 64.2% of ticks vx>0.
First-10-ticks vx mean +0.007 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.031..+0.030 m (foot-frame).
Foot Fz mean total 321 N, per-foot max 1497 N, p99 514 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.57 rad, |qdot| max 7.57 rad/s, |tau| max 103 N·m, accel z mean 9.57.
Episode ends: pitch>0.3 1, pitch<-0.3 2, |roll|>0.3 1, other/capped 15.
Action coverage (span/bounds): synergy 0.48..0.50, stiffness 0.00..0.00, damping 0.00..0.00, cpg_phase 0.00, foot_place 0.00/0.00.
Target variation: vx std 0.000, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 667212/667212 values match.

Verdict: FAIL: mean vx not forward — do not train inverse head; WARN: narrow action coverage min 0.00
