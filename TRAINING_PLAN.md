# Training Plan — Five-Stage Ladder (user-defined, 2026-12-13)

> The training goal is realised as a ladder. Each stage must pass its
> gate before the next begins; algorithm optimisation and model
> training happen *inside* every stage, on the data that stage
> collects. This replaces the earlier stage numbering (calibration /
> babbling / BC / RL / sim-to-real): those learning methods still
> exist, nested inside the stages below where they belong.
>
> Status: Stage 1 profile and Stage 2 baseline measured on the
> 12-DOF example biped in MuJoCo (see `data/stage1_body_profile.md`,
> `data/stage2_static_baseline.md`). No stage has run on a real robot.
> Robot type is still undecided; the pipeline is per-body, so Stages
> 1–2 re-run on whichever body is chosen.

## Principle

After a robot gets a body, train on *that* body first, then command
it. The spinal layer is generic and always protects the body
(reflexes, veto, α decay to baseline); the cerebellar model is
body-specific and is what each stage trains; the cortical main brain
only issues target vectors. A new body — or the same body with
different wear/payload — re-enters the ladder at Stage 1.

## Stage 1 — Know the body: inventory and limits

**Goal:** a complete, measured profile of every connected body part
before any behaviour training.

1. Inventory all connected parts (joints, actuators, sensors, links).
2. Take the body's own declared limits first (vendor spec / MJCF):
   angle range, torque/force limit, velocity limit, direction/sign
   convention, geometry and mass.
3. Where limits are missing or unverified, probe actively: drive each
   joint slowly toward and past its limit in a harness (suspended,
   reduced speed/torque on real hardware) and record all feedback —
   **blocking** (where motion stops and why: joint limit vs
   self-collision vs torque saturation), **speed**, **angle**,
   **force/torque**, **direction** — as the basis for later behaviour
   optimisation.
4. Output is a machine-readable body profile
   (`data/stage1_body_profile.json`) consumed by every later stage:
   safe ranges, blocking map, gravity-torque profile, CoM and support
   polygon.

**Training inside the stage:** probing traces are the first
forward-model data (action → next body state) at joint level.
**Gate:** every DOF profiled; no joint with unknown limit, blocking
cause, or sign convention. **Safety:** harness on, probing speed and
torque capped well below declared limits until blocking is mapped.

*Measured on the example biped (2026-12-13): 12 joints profiled;
hip_roll is blocked inward by leg–leg self-collision at ≈0.504 rad,
before its declared 0.6 rad limit; MuJoCo joint limits are soft
(overshoot up to ≈0.077 rad under PD drive); no velocity or separate
force limits are declared in this MJCF. Total mass 37.5 kg, nominal
CoM margin 0.101 m.*

## Stage 2 — Body shape and stable static posture

**Goal:** a shape model good enough to plan parameters against, and a
stable standing posture. Stage completes at stable statics.

1. Body shape from, in priority order: body documentation (MJCF/URDF/
   CAD) → video capture / visual reconstruction → default humanoid
   proportions as the starting prior.
2. Refine shape parameters (link lengths, masses, CoM, foot geometry)
   through repeated trials: predicted vs measured response.
3. Optimise static posture: PD gains, CoM placement over the support
   polygon, ankle/hip strategy; train the cerebellar corrections on
   standing data (forward head first, inverse head against the
   standing teacher).

**Gate (proposed):** 60 s stable standing, roll/pitch RMS < 0.02 rad,
CoM margin > 0 throughout, α raised in steps (0 → 0.3 → 0.6 → 1.0),
then the same under small pushes. **Safety:** harness until the gate
passes at α = 0 with the spinal layer alone.

*Baseline measured on the example biped (2026-12-13): spinal PD hold
only, α = 0. Undisturbed standing lasts the full 60 s at every
stiffness × damping cell (roll/pitch RMS ≤0.004 rad) — undisturbed
statics do not discriminate. Under a 0.2 s horizontal torso push the
recovery envelope is only ≈50 N in each direction (backward weakest:
fails at 50 N at low/mid gains, consistent with the smaller heel-side
support margin), and 100 N topples it at every gain cell tested. See
`data/stage2_static_baseline.md` and `data/stage2_push_recovery.md`.
Widening that envelope is the Stage 2 optimisation target; standing
still alone is not Stage 2 completion.*

## Stage 3 — In-place extreme motions, part by part

**Goal:** every body part can move through its range while the robot
stays balanced, without travelling.

1. Curriculum by number of moving parts: 1 part moves, the rest hold
   still, balance maintained → 2 parts → … → all parts moving.
2. Curriculum by amplitude: 25% → 50% → 75% → 100% of the Stage 1
   safe range (blocking map respected, not just declared limits).
3. This is where motor babbling, forward/inverse learning and
   behaviour cloning mainly live: collect (obs, action, next_state)
   at scale, vary targets per episode, audit every dataset before
   training on it (sign, coverage, episode structure, force tails).

**Gate (proposed):** each part reaches ≥90% of its safe range in
place without a fall; all-parts motion holds balance for 30 s;
forward-model RMSE below the α health threshold on held-out data.
**Safety:** α capped (≤0.5) until the gate passes; spinal veto and
reflexes always live.

## Stage 4 — Displacement: walk, run, single support

**Goal:** move through space without falling, at increasing speed
and decreasing support.

1. Slow walking → normal walking → fast walking → running → movement
   completed on a single supporting part (single-leg support phases,
   hopping/stepping recovery).
2. Vary commanded velocity/direction/height per episode so the model
   learns target response, not one gait. DAgger corrections and
   world-model RL belong here, reward = velocity tracking − energy −
   fall penalty.
3. Pushes, slopes and payload changes enter as robustness trials
   before the gate, not after.

**Gate (proposed):** commanded speeds tracked within agreed error
over agreed distance/time with zero falls across the trial set,
including single-support phases. **Safety:** α cap raised only per
passed trial set; harness/e-stop on real hardware until free walking
passes in sim and shadow mode.

## Stage 5 — Unavoidable falls: minimum damage

**Goal:** when external force or unknown factors make a fall
unavoidable, fall with minimum damage to the body, using the
surroundings for stability, without damaging the surroundings.

1. Detect inevitability early (prediction error, CoM/ZMP beyond
   recoverable region, impact imminent) — this is a spinal-reflex
   timescale decision, prepared by the cerebellar model.
2. Choose the fall: direction, which parts take the impact, compliant
   yielding instead of stiff resistance, protect head/torso and
   fragile parts, spread impact over time and area.
3. Use the environment: brace against walls/furniture, grab supports,
   slide rather than slam — while capping swing amplitude and contact
   force near objects/people so the surroundings are not damaged.
4. Train in sim with varied pushes, trips and support failures;
   reward is damage proxies (peak impact force/energy per part,
   head/torso impact, environment contact force), not just survival.

**Gate (proposed):** across the fall trial set, peak part impact and
environment contact force below agreed thresholds, no head-first
impacts, and a controlled get-up or safe rest pose afterwards.

## Cross-cutting rules (all stages)

- **Per-body:** Stages 1–2 re-run for every individual body;
  manufacturing error and wear make the profile and internal model
  body-specific. Later stages fine-tune rather than restart.
- **α discipline:** model authority rises only per passed gate
  (shadow α = 0 → 0.3 → 0.6 → 1.0); timeout, large prediction error
  or illegal output decays α smoothly back to the spinal baseline.
- **Audit before training:** every collected dataset is audited
  (direction/sign vs target, action coverage, episode boundaries,
  force tails) before it trains anything.
- **Lifelong adaptation:** small learning rate in service, only when
  prediction error is low and α high; never adapt during a fall or
  reflex.
- **Decisions executed 2026-12-13** (see
  `data/decision_execution_checklist.md`): mapping (a) fixed
  anatomical synergy + joint-group gains (`sim/spinal_mapping.py`,
  rank 8), forward head conditioned on the actually-issued action,
  body-frame lin_vel/accel + foot-frame CoP + yaw zeroed, body =
  Unitree G1 legs-only. Old example-biped datasets (v1/v2) are
  superseded; do not train on them.

## What this plan deliberately does NOT do

- It does not train the upper main-brain LLM/VLA (use an existing model).
- It does not replace the spinal layer with learning — the spinal
  layer is the safety baseline for the entire life of the robot.
- It does not claim example-biped sim results prove anything about a
  real body. They prove the pipeline runs and measure its baselines.
