# Dataset audit — g1_stage3_merged_v3.npz

obs (3322665, 89), action (3322665, 27), next_state (3322665, 39), 3680 episodes, ep_len mean 903 min 321 max 1000, total 3322665 ticks (6645.3 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.003 m/s vs target mean +0.085 (target range -0.30..+0.80); 63.0% of ticks vx>0.
First-10-ticks vx mean +0.001 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.055..+0.125 m, y range -0.035..+0.035 m (foot-frame).
Foot Fz mean total 317 N, per-foot max 2033 N, p99 863 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 1.21 rad, |qdot| max 14.43 rad/s, |tau| max 139 N·m, accel z mean 9.51.
Episode ends: pitch>0.3 362, pitch<-0.3 706, |roll|>0.3 847, other/capped 2612.
Action coverage (span/bounds): synergy 1.00..1.00, stiffness 0.63..0.70, damping 0.61..0.67, cpg_phase 0.73, foot_place 0.80/0.78.
Target variation: vx std 0.204, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 129440415/129440415 values match.

Verdict: no blocking defect found by these checks; forward-head Stage-3 training may proceed once a torch environment exists (inverse weight 0 on babbling).
