# com_v1 full dataset audit

identity g1_babbling_v1_com_v1: eps 400 vs 400, ticks 307340 vs 307340, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_stage3_curriculum_v1_com_v1: eps 400 vs 400, ticks 365498 vs 367636, ep_lens_equal=False, shared-dims max abs diff=0.0
identity g1_babbling_v2_com_v1: eps 400 vs 400, ticks 303102 vs 303102, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_stage3_curriculum_v2_com_v1: eps 400 vs 400, ticks 368334 vs 368334, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_phase3_push_v1_com_v1: eps 600 vs 600, ticks 578165 vs 578165, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_phase3_initstate_v1_com_v1: eps 360 vs 360, ticks 318827 vs 318827, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_phase3_domain_v1_com_v1: eps 360 vs 360, ticks 341410 vs 341410, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_phase3_curriculum_v1_com_v1: eps 400 vs 400, ticks 393044 vs 393044, ep_lens_equal=True, shared-dims max abs diff=0.0
identity g1_phase3_target_v1_com_v1: eps 360 vs 360, ticks 344807 vs 344807, ep_lens_equal=True, shared-dims max abs diff=0.0
stratum normal: 2720 eps 2400952 ticks fall-proxy 1121/2720 (41.2%)
  com_x[-0.540,0.560] p1/p99 [-0.315,0.278] com_y[-0.427,0.417] h[0.412,0.785] |vel|p99 0.71 max 1.40 |capture|p99 0.512 max 0.868
stratum passive: 960 eps 871814 ticks fall-proxy 319/960 (33.2%)
  com_x[-0.541,0.558] p1/p99 [-0.358,0.336] com_y[-0.391,0.397] h[0.416,0.765] |vel|p99 1.09 max 2.01 |capture|p99 0.633 max 1.066
stratum mass: 720 eps 683553 ticks fall-proxy 105/720 (14.6%)
  com_x[-0.623,0.589] p1/p99 [-0.339,0.149] com_y[-0.391,0.413] h[0.419,0.805] |vel|p99 0.49 max 1.23 |capture|p99 0.389 max 0.919
stratum missing: 360 eps 335044 ticks fall-proxy 115/360 (31.9%)
  com_x[-0.567,0.575] p1/p99 [-0.258,0.238] com_y[-0.651,0.438] h[0.408,0.752] |vel|p99 0.60 max 1.36 |capture|p99 0.492 max 0.870
stratum posture: 360 eps 307444 ticks fall-proxy 115/360 (31.9%)
  com_x[-0.532,0.498] p1/p99 [-0.343,0.121] com_y[-0.418,0.372] h[0.426,0.731] |vel|p99 0.67 max 1.19 |capture|p99 0.485 max 0.800
g1_stage3_merged_v2_com_v1: obs(1344274, 99) next(1344274, 44) 1600 eps, finite OK, yaw max 0.0
g1_stage3_merged_com_v1: obs(4598807, 99) next(4598807, 44) 5120 eps, finite OK, yaw max 0.0

Verdict: see identity lines above; training may proceed if identity holds (or deviations are recorded as confounds).

Correction: curriculum_v1 identity line above compares only when tick
counts match; actual check: first 24,731 ticks identical to old v1,
then trajectories diverge (chaotic sensitivity / collector evolution),
total ticks 365,498 vs 367,636 (-0.6%). All other 8 sources reproduce
exactly (tick counts and shared dims). Recorded as confound.
