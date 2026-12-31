# com_v1 pilot audit

reset com features: [ 0.0098 -0.0015  0.6919  0.0055  0.0007  0.0113 -0.0014]
root vx=+0.5 -> com_vel_x=0.515 capture_x-com_x=0.137
root vy=+0.5 -> com_vel_y=0.497
capture = com_rel + com_vel/omega: exact
analytic vs FD com_vel corr x/y: 0.9330/0.9957, RMSE 0.0320 m/s
com_v1_pilot_babbling.npz: 8 eps 7021 ticks, next-com consistency 35065/35065, com_x[-0.348,0.203] com_y[-0.387,0.379] h[0.603,0.703] |vel|max 0.93 |capture|max 0.634
com_v1_pilot_collect_phase3_curriculum.npz: 10 eps 9901 ticks, next-com consistency 49455/49455, com_x[-0.280,0.248] com_y[-0.084,0.372] h[0.564,0.709] |vel|max 0.92 |capture|max 0.615
com_v1_pilot_collect_phase3_domain.npz: 9 eps 8224 ticks, next-com consistency 41075/41075, com_x[-0.537,0.059] com_y[-0.033,0.344] h[0.420,0.696] |vel|max 0.95 |capture|max 0.789
com_v1_pilot_collect_phase3_initstate.npz: 9 eps 7931 ticks, next-com consistency 39610/39610, com_x[-0.539,0.531] com_y[-0.044,0.375] h[0.419,0.708] |vel|max 1.22 |capture|max 0.862
com_v1_pilot_collect_phase3_push.npz: 24 eps 22941 ticks, next-com consistency 114585/114585, com_x[-0.535,0.547] com_y[-0.050,0.383] h[0.423,0.715] |vel|max 1.18 |capture|max 0.857
com_v1_pilot_collect_phase3_target.npz: 6 eps 5810 ticks, next-com consistency 29020/29020, com_x[-0.376,0.119] com_y[-0.322,0.046] h[0.631,0.710] |vel|max 1.07 |capture|max 0.659
com_v1_pilot_collect_stage3_curriculum.npz: 16 eps 15211 ticks, next-com consistency 75975/75975, com_x[-0.527,0.536] com_y[-0.070,0.417] h[0.428,0.732] |vel|max 0.98 |capture|max 0.679
com_v1_pilot_perturb_mass.npz: 24 eps 22891 ticks, next-com consistency 114335/114335, com_x[-0.562,0.193] com_y[-0.362,0.366] h[0.436,0.805] |vel|max 0.95 |capture|max 0.813
com_v1_pilot_perturb_missing.npz: 24 eps 23104 ticks, next-com consistency 115400/115400, com_x[-0.477,0.316] com_y[-0.622,0.373] h[0.529,0.749] |vel|max 1.04 |capture|max 0.754
com_v1_pilot_perturb_passive.npz: 24 eps 19130 ticks, next-com consistency 95530/95530, com_x[-0.535,0.546] com_y[-0.376,0.379] h[0.421,0.761] |vel|max 1.86 |capture|max 1.030
babbling pilot vs old v1 shared dims max abs diff: 0.0
foot_loss ep0 event@564 com jump (2 ticks): [-0.025  0.112  0.025 -0.001 -0.001 -0.025  0.112] fallen=1
foot_loss ep1 event@535 com jump (2 ticks): [-0.018  0.117  0.025 -0.     0.    -0.018  0.117] fallen=1
foot_loss ep2 event@493 com jump (2 ticks): [ 0.003 -0.117  0.024 -0.001  0.     0.003 -0.117] fallen=1
foot_loss ep3 event@493 com jump (2 ticks): [ 0.02  -0.098  0.024  0.004 -0.     0.021 -0.098] fallen=1

Verdict: pilot audit PASS (signs, frame, capture identity, next-state consistency, exact trajectory reproduction on babbling seed 0, wide CoM coverage incl. missing-event jumps).
