# Stage 1 body profile — inventory, declared limits, active probing

Body: `third_party/mujoco_menagerie/unitree_g1/scene.xml`. Total mass 33.341 kg, 35 DOF incl. freejoint, sensors: imu-torso-angular-velocity, imu-torso-linear-acceleration, imu-pelvis-angular-velocity, imu-pelvis-linear-acceleration.

Nominal standing CoM [0.0033, 0.0001, 0.6919] m, support polygon {'x_min': -0.055, 'x_max': 0.125, 'y_min': -0.1535, 'y_max': 0.1535}, CoM margin 0.0583 m.

| joint | axis | range (deg) | gravity torque peak (N·m) | reached + / − (rad) | blocking torque + / − (N·m) | self-collision at extremes |
|---|---|---|---|---|---|---|
| left_hip_pitch_joint | [0.0, 1.0, 0.0] | -145.0…165.0 | 20.19 @ 1.5272 rad | 2.8693 / -2.532 | 35.35 / 1.07 | min: ~; max: ~ |
| left_hip_roll_joint | [1.0, 0.0, 0.0] | -30.0…170.0 | 17.79 @ 1.5126 rad | 2.873 / -0.4643 | 23.68 / 20.51 | min: ~; max: ~ |
| left_hip_yaw_joint | [0.0, 0.0, 1.0] | -158.0…158.0 | 0.61 @ -1.6086 rad | 2.7593 / -2.7603 | 57.41 / 54.72 | none |
| left_knee_joint | [0.0, 1.0, 0.0] | -5.0…165.0 | 4.5 @ 1.6435 rad | 2.8808 / -0.0894 | 8.97 / 66.33 | none |
| left_ankle_pitch_joint | [0.0, 1.0, 0.0] | -50.0…30.0 | 0.25 @ -0.8727 rad | 0.5243 / -0.873 | 2.36 / 10.18 | none |
| left_ankle_roll_joint | [1.0, 0.0, 0.0] | -15.0…15.0 | 0.03 @ 0.2618 rad | 0.262 / -0.2621 | 15.27 / 11.92 | none |
| right_hip_pitch_joint | [0.0, 1.0, 0.0] | -145.0…165.0 | 20.19 @ 1.5272 rad | 2.8752 / -2.5319 | 7.49 / 52.39 | min: ~; max: ~ |
| right_hip_roll_joint | [1.0, 0.0, 0.0] | -170.0…30.0 | 17.79 @ -1.5126 rad | 0.4658 / -2.8703 | 16.6 / 31.95 | min: ~; max: ~ |
| right_hip_yaw_joint | [0.0, 0.0, 1.0] | -158.0…158.0 | 0.61 @ 1.6086 rad | 2.7596 / -2.7591 | 57.35 / 40.32 | none |
| right_knee_joint | [0.0, 1.0, 0.0] | -5.0…165.0 | 4.5 @ 1.6435 rad | 2.8804 / -0.0908 | 5.31 / 69.1 | none |
| right_ankle_pitch_joint | [0.0, 1.0, 0.0] | -50.0…30.0 | 0.25 @ -0.8727 rad | 0.5244 / -0.8731 | 20.88 / 16.09 | none |
| right_ankle_roll_joint | [1.0, 0.0, 0.0] | -15.0…15.0 | 0.03 @ -0.2618 rad | 0.2621 / -0.2619 | 21.28 / 5.02 | none |
| waist_yaw_joint | [0.0, 0.0, 1.0] | -150.0…150.0 | 0.0 @ -2.618 rad | 2.6199 / -2.6192 | 7.22 / 1.27 | none |
| waist_roll_joint | [1.0, 0.0, 0.0] | -29.8…29.8 | 9.59 @ -0.52 rad | 0.5224 / -0.5239 | 5.52 / 3.98 | min: ~; max: ~ |
| waist_pitch_joint | [0.0, 1.0, 0.0] | -29.8…29.8 | 10.25 @ -0.52 rad | 0.5231 / -0.5221 | 25.36 / 50.0 | none |
| left_shoulder_pitch_joint | [0.0, 1.0, 0.0] | -177.0…153.0 | 6.31 @ 1.7105 rad | 2.6715 / -3.0918 | 14.66 / 3.13 | min: ~ |
| left_shoulder_roll_joint | [1.0, 0.0, 0.0] | -91.0…129.0 | 5.96 @ -1.5882 rad | 2.2529 / -0.0618 | 1.52 / 18.56 | min: ~ |
| left_shoulder_yaw_joint | [0.0, 0.0, 1.0] | -150.0…150.0 | 0.19 @ -2.3998 rad | 2.6185 / -2.6186 | 13.55 / 7.97 | none |
| left_elbow_joint | [0.0, 1.0, 0.0] | -60.0…120.0 | 1.85 @ -0.2618 rad | 2.0966 / -1.048 | 0.38 / 8.28 | none |
| left_wrist_roll_joint | [1.0, 0.0, 0.0] | -113.0…113.0 | 0.0 @ -1.4791 rad | 1.9723 / -1.9725 | 3.95 / 11.5 | none |
| left_wrist_pitch_joint | [0.0, 1.0, 0.0] | -92.5…92.5 | 0.39 @ -1.4799 rad | 1.608 / -1.6086 | 0.27 / 0.31 | min: ~; max: ~ |
| left_wrist_yaw_joint | [0.0, 0.0, 1.0] | -92.5…92.5 | 0.18 @ 1.3453 rad | 1.6093 / -1.6147 | 5.0 / 5.0 | max: ~ |
| right_shoulder_pitch_joint | [0.0, 1.0, 0.0] | -177.0…153.0 | 6.31 @ 1.7105 rad | 2.6717 / -3.0915 | 1.64 / 1.88 | min: ~ |
| right_shoulder_roll_joint | [1.0, 0.0, 0.0] | -129.0…91.0 | 5.96 @ 1.5882 rad | 0.0632 / -2.2528 | 21.23 / 15.62 | max: ~ |
| right_shoulder_yaw_joint | [0.0, 0.0, 1.0] | -150.0…150.0 | 0.19 @ 2.3998 rad | 2.6186 / -2.6185 | 8.05 / 4.92 | none |
| right_elbow_joint | [0.0, 1.0, 0.0] | -60.0…120.0 | 1.85 @ -0.2618 rad | 2.0958 / -1.0478 | 9.04 / 9.24 | none |
| right_wrist_roll_joint | [1.0, 0.0, 0.0] | -113.0…113.0 | 0.0 @ 1.4791 rad | 1.9723 / -1.9723 | 18.26 / 3.89 | none |
| right_wrist_pitch_joint | [0.0, 1.0, 0.0] | -92.5…92.5 | 0.39 @ -1.4799 rad | 1.6082 / -1.6109 | 1.17 / 5.0 | min: ~; max: ~ |
| right_wrist_yaw_joint | [0.0, 0.0, 1.0] | -92.5…92.5 | 0.18 @ -1.3453 rad | 1.6146 / -1.61 | 5.0 / 5.0 | min: ~ |

Actuator limits per joint are in the JSON (ctrl_range = position range, force_range = torque limit for this position-actuator MJCF).

Probing method: torso pinned (suspended harness), other joints PD-hold neutral, probed joint ramped at 0.5 rad/s to 0.35 rad past its declared limit. Blocking onset = tracking error exceeds 0.05 rad. Full feedback traces are summarised in the JSON; per-tick traces are collected in Stage 3 babbling, not here.

Missing declared limits in this body: joint velocity limits, separate force limits, temperature/current limits. On a real body these come from the vendor spec first; probing is the fallback, at reduced speed/torque with a harness.

## G1-specific findings (2026-12-13)

- Model: MuJoCo Menagerie `unitree_g1/scene.xml` (commit 526cc49), 29 DOF
  (12 leg + 3 waist + 14 arm), 33.34 kg in-model vs ~35 kg vendor spec.
- Knee force range in MJCF is 139 N·m, above Unitree's stated 90 (base) /
  120 (EDU) N·m. Treat MJCF torque limits as simulator values, not
  hardware limits; cap at vendor values before any real-body work.
- Hip roll inward is blocked at ≈0.465 rad, before the declared
  0.524 rad limit (leg–leg self-collision) — same blocking pattern as
  the example biped. Shoulder roll inward blocks near 0.06 rad against
  the torso, far inside its declared range.
- CoM margin at home pose is 0.058 m, heel-side smallest (support
  x −0.055…0.125 m): backward pushes are the weak direction, as on the
  example biped.
- No joint velocity limits declared in the MJCF.
