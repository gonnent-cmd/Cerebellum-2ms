# Dataset audit — g1_babbling_v1.npz

obs (307340, 89), action (307340, 27), next_state (307340, 39), 400 episodes, ep_len mean 768 min 422 max 1000, total 307340 ticks (614.7 s).
NaN/inf: obs False, action False, next False.
Body-frame vx mean +0.090 m/s vs target mean +0.410 (target range +0.00..+0.80); 74.7% of ticks vx>0.
First-10-ticks vx mean -0.015 m/s (sign check).
Yaw obs max |.| 0.00e+00 (must be 0), next yaw max 0.00e+00.
CoP x range -0.053..+0.123 m, y range -0.034..+0.033 m (foot-frame).
Foot Fz mean total 318 N, per-foot max 1702 N, p99 980 N (heavy tail: report forward RMSE excluding top-1% |Fz| ticks).
|q| max 0.85 rad, |qdot| max 14.43 rad/s, |tau| max 124 N·m, accel z mean 9.33.
Episode ends: pitch>0.3 98, pitch<-0.3 128, |roll|>0.3 207, other/capped 174.
Action coverage (span/bounds): synergy 0.72..0.78, stiffness 0.61..0.70, damping 0.58..0.66, cpg_phase 0.64, foot_place 0.79/0.77.
Target variation: vx std 0.229, height 0.79..0.79.
next_state[t] == state fields of obs[t+1] within episodes: 11970660/11970660 values match.

Verdict: no blocking defect found by these checks; forward-head Stage-3 training may proceed once a torch environment exists (inverse weight 0 on babbling).
