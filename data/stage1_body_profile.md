# Stage 1 body profile — inventory, declared limits, active probing

Body: `biped12.xml` (example biped unless a real MJCF is passed). Total mass 37.514 kg, 18 DOF incl. freejoint, sensors: gyro, accel, vel.

Nominal standing CoM [0.0011, 0.0, 0.6941] m, support polygon {'x_min': -0.1, 'x_max': 0.14, 'y_min': -0.155, 'y_max': 0.155}, CoM margin 0.1011 m.

| joint | axis | range (deg) | gravity torque peak (N·m) | reached + / − (rad) | blocking torque + / − (N·m) | self-collision at extremes |
|---|---|---|---|---|---|---|
| hip_roll_L | [1.0, 0.0, 0.0] | -34.4…34.4 | 20.97 @ 0.6 rad | 0.605 / -0.5042 | 16.06 / 11.97 | min: shin_L_geom~shin_R_geom, shin_L_geom~thigh_R_geom, thigh_L_geom~shin_R_geom, thigh_L_geom~thigh_R_geom |
| hip_pitch_L | [0.0, 1.0, 0.0] | -68.8…68.8 | 34.69 @ -1.2 rad | 1.2098 / -1.2098 | 15.8 / 15.8 | none |
| hip_yaw_L | [0.0, 0.0, 1.0] | -28.6…28.6 | 0.0 @ -0.5 rad | 0.5473 / -0.5473 | 14.08 / 14.26 | none |
| knee_L | [0.0, 1.0, 0.0] | -5.7…114.6 | 9.5 @ 1.5625 rad | 2.0219 / -0.1219 | 15.4 / 15.18 | none |
| ankle_pitch_L | [0.0, 1.0, 0.0] | -45.8…45.8 | 0.33 @ -0.8 rad | 0.8666 / -0.8666 | 13.45 / 13.45 | none |
| ankle_roll_L | [1.0, 0.0, 0.0] | -28.6…28.6 | 0.12 @ 0.5 rad | 0.5758 / -0.5758 | 12.99 / 13.02 | none |
| hip_roll_R | [1.0, 0.0, 0.0] | -34.4…34.4 | 20.97 @ -0.6 rad | 0.5042 / -0.605 | 11.97 / 16.06 | max: shin_L_geom~shin_R_geom, shin_L_geom~thigh_R_geom, thigh_L_geom~shin_R_geom, thigh_L_geom~thigh_R_geom |
| hip_pitch_R | [0.0, 1.0, 0.0] | -68.8…68.8 | 34.69 @ -1.2 rad | 1.2098 / -1.2098 | 15.8 / 15.8 | none |
| hip_yaw_R | [0.0, 0.0, 1.0] | -28.6…28.6 | 0.0 @ -0.5 rad | 0.5473 / -0.5473 | 14.26 / 14.08 | none |
| knee_R | [0.0, 1.0, 0.0] | -5.7…114.6 | 9.5 @ 1.5625 rad | 2.0219 / -0.1219 | 15.4 / 15.18 | none |
| ankle_pitch_R | [0.0, 1.0, 0.0] | -45.8…45.8 | 0.33 @ -0.8 rad | 0.8666 / -0.8666 | 13.45 / 13.45 | none |
| ankle_roll_R | [1.0, 0.0, 0.0] | -28.6…28.6 | 0.12 @ -0.5 rad | 0.5758 / -0.5758 | 13.02 / 12.99 | none |

Actuator torque clamp (ctrlrange): hip_roll_L [-150.0, 150.0] (same for all joints in this MJCF; see JSON for per-joint values).

Probing method: torso pinned (suspended harness), other joints PD-hold neutral, probed joint ramped at 0.5 rad/s to 0.35 rad past its declared limit. Blocking onset = tracking error exceeds 0.05 rad. Full feedback traces are summarised in the JSON; per-tick traces are collected in Stage 3 babbling, not here.

Missing declared limits in this body: joint velocity limits, separate force limits, temperature/current limits. On a real body these come from the vendor spec first; probing is the fallback, at reduced speed/torque with a harness.
