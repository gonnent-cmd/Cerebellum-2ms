# Observation reference-frame audit, 2026-12-12

Follow-up to `mujoco_babbling_v2_forward_baseline.md` §2, which proposed
deriving body-frame velocity offline (v2b) and left two caveats open:
`base_accel` is world-frame, and the frame of `base_ang_vel` was
unverified. This audit settles the second and inventories **every**
obs / next_state field by frame. Reproduce with
`.venv-mujoco/bin/python scripts/audit_obs_frames.py`. No data or code
semantics were changed; this is preparation for the pending
body-frame decision, and it applies to both branches (example biped /
Unitree G1), since it is about observation semantics, not the body.

## Headline: ang_vel is already body-frame — do not rotate it

MuJoCo's freejoint qvel is asymmetric: `qvel[0:3]` (linear) is
world-frame, `qvel[3:6]` (angular) is body-frame. Verified two ways:

1. **Live experiment.** Torso yawed +90° (body x pointing along world
   +y), gravity off, 1 ms step. `qvel lin=(1,0,0)` moved the torso
   +1 mm along **world** x. `qvel ang=(1,0,0)` produced a rotation
   increment of (1, 0, 0) mrad in the **body** frame — i.e. about
   world +y, not world +x.
2. **From v2 itself.** The per-tick rotation increment
   `R(rpy)^T R(rpy_next) / dt` (body) matches stored `ang_vel`
   (midpoint of obs/next) with RMSE **0.018 rad/s**; the world-frame
   increment `R(rpy_next) R(rpy)^T / dt` gives **0.215 rad/s**, and
   0.387 rad/s on the 22.3% of ticks with |yaw| > 0.3. The residual
   0.018 is finite-difference/timing noise, not a frame mismatch.

So in a v2b conversion, rotating `ang_vel` alongside `lin_vel` — the
obvious symmetric move — would corrupt a field that is already
correct. The earlier report's caution ("should be verified before
assuming it needs one") is now resolved: it needs none.

## Full frame inventory (obs 89 / next_state 39)

| Field | Slice | Frame | v2b action if body-frame semantics approved |
|---|---|---|---|
| q, qdot, tau | obs 0:36, next 0:24 | joint/body | none |
| roll, pitch | obs 36:38, next 24:26 | body-vs-gravity | none |
| **yaw** | obs 38, next 26 | **absolute world heading** | decision needed (below) |
| **lin_vel** | obs 39:42, next 30:33 | **world** | rotate `R(rpy)^T v` (exact, offline) |
| ang_vel | obs 42:45, next 27:30 | body (verified above) | **none — do not rotate** |
| **accel** | obs 45:48 | **world** (finite diff of world lin_vel + [0,0,9.81]) | rotate whole vector; result is IMU-style specific force in body frame (exact, offline) |
| foot Fz, contact | obs 48:52, next 33:35 | scalar | none |
| **foot CoP** | obs 52:56, next 35:39 | **world-xy** offset from foot origin, clipped ±0.12 m | only approximate offline (below) |
| target | obs 56:62 | body command (vx, vy, yaw rate, height, phase) | none — this is why body-frame lin_vel is the consistent semantics |
| efference copy | obs 62:89 | action space | none |

Correction sizes on v2 (mean |body − world| per axis): lin_vel
(0.056, 0.113, 0.115) m/s; accel (1.25, 0.88, 0.28) m/s² — the accel
correction is large because rotating also moves the +9.81 gravity
term into body x/y whenever the torso rolls/pitches, which is exactly
what a real IMU would report.

## The two fields a lin_vel-only v2b would leave world-anchored

**CoP (52:56).** Stored as world-xy offset from the foot body origin
(`sim/mujoco_sim.py._foot_contact`). Yaw-rotating it changes it by
0.021–0.023 m on average (p90 0.061 m) on contact ticks — against a
foot half-length of 0.12 m, that is not a rounding error. But exact
foot-frame CoP **cannot** be recovered offline from v2: the z
component of the offset was never stored (torso height isn't in obs
either), and the x component is clipped at +0.12 m on 36% (L) / 32%
(R) of contact ticks, so the toe-loading tail is already destroyed.
Foot *orientation* is exactly reconstructible from q + rpy (joint
chain Rx·Ry·Rz·Ry·Ry·Rx per leg, verified against MuJoCo xmat to
1e-16), but orientation alone doesn't fix the missing z/clipping.
Live check (10 babbling episodes, 11,654 contact samples): stored
world-xy CoP differs from true foot-frame CoP by 0.038 m mean
(p90 0.094 m); yaw-rotating the stored value cuts that to 0.015 m
mean (p90 0.031 m). So yaw-rotation is a worthwhile approximation,
not an exact conversion — and any future collection (either branch)
should store CoP in the foot frame directly, with a clip wider than
the foot's +0.14 m toe extent.

**Yaw (obs 38, next 26).** Absolute heading, drifting to ±1.04 rad
in v2 (std 0.27). Even after rotating lin_vel/accel/CoP, keeping
absolute yaw means the observation is not rotation-invariant: the
same body state at a different heading is a different input, and the
forward head must spend capacity predicting absolute `yaw_next`.
Balance control itself needs roll/pitch and yaw *rate* (already in
ang_vel and the target slice), not absolute heading. Options, all
keeping 89/66 dims: (a) zero yaw in obs and next_state — simplest,
fully heading-invariant, loses heading-drift information the main
brain might want back from the cerebellum; (b) keep yaw — main brain
retains heading, model pays the invariance cost; (c) replace with
sin/cos is not possible in one slot without changing dims. This is a
design choice for the user, bundled with the body-frame decision.

## What "approve body-frame semantics" should now mean

The pending decision from the forward-baseline report was scoped as
lin_vel only. This audit widens it to a package, still reversible and
still no re-collection for the exact parts:

1. Rotate lin_vel (obs + next) and accel (obs) by `R(rpy)^T` — exact.
2. Do **not** rotate ang_vel — already body-frame (verified above).
3. CoP: yaw-rotate as an approximation for v2b (0.038 → 0.015 m mean
   error vs true foot frame), and fix the collector to store
   foot-frame CoP with a wider clip for any future data.
4. Yaw: zero it (option a) or keep it (option b) — user decision.
5. Downstream code that reads world vx must move with the semantics:
   reward in `sim/mujoco_sim.py` (`obs[39]` vs TARGET_VX) and the
   mock/data generators' lin_vel construction. Normalizers are
   refit from data, so they follow automatically.

Nothing here picks the example-biped vs G1 fork, and nothing has been
implemented: v2 is untouched, no v2b file written, collector unchanged.
