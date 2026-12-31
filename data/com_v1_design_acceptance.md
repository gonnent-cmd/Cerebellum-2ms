# com_v1 design: extensibility, fall records, acceptance mapping

User decisions 2026-12-29. This round = forward-model retrain with
per-tick CoM parameters; it covers only the in-place posture subset
of the final acceptance list below. Nothing here claims the rest.

## Extensibility (loss scope will expand with compute)
- Fixed edition scope: single-side segment loss + single-joint
  failure. Whole-limb loss belongs to the adaptive edition.
- Extension points, deliberately not hard-coded shut:
  * Interface is append-only versioned (89 -> 96 -> 99); new
    quantities append new slices, old indices never move.
  * Missing types are an enumerated list in
    scripts/collect_com_perturb.py (MISSING_TYPES x side cells);
    adding whole-limb / multi-segment / torso-damage types is new
    cells + labels, no schema change.
  * Support mode is a continuous scalar (0 double, +1 left, -1
    right); future modes (hands, knees, quadruped) extend the
    encoding or append a support-polygon descriptor slice.
  * Support-centre weights (sim support_weights) generalise to
    N contact points when hands/knees become supports.
  * Target posture is continuous (desired CoM xy/height/support
    mode) with category auxiliary, per user decision.

## CoM outside support: current policy + fall records
Current: spinal baseline + no stepping, hold balance as long as
possible. Fall parameters are recorded for later stepping training
(data/com_v1_fall_records.npz via scripts/extract_fall_records.py):
per fallen episode — source, out-of-support tick (capture point
beyond support rect x[-0.055,0.125] y[-0.1535,0.1535] rel centre
approx), CoM/capture trajectory window, tilt + angular velocity,
support margin, fall direction, final CoM xy (landing proxy).
Stage 5 (minimum-damage fall) is the last resort when stepping and
crouching cannot recover; after Stage 5 training it runs
concurrently with Stage 4: CoM out of support -> step + crouch +
prepare the no-recovery plan at the same time. Not trained now.

## Final acceptance (user-defined) mapped to stages
| Acceptance item | Stage | Needs beyond current G1 legs-12DOF | This round |
|---|---|---|---|
| Fixed posture: two-leg, horse stance | 2-3 | — | posture batch (stand/crouch) |
| Fixed posture: single-leg | 3 | — | single L/R cells (frontier) |
| Fixed posture: quadruped, handstand | 3+ | upper-body control, arm torque | not covered |
| Light impact, stay stable | 2-3 | impact grading | push/passive batches |
| Medium impact, balance, no damage to surroundings | 3-4 | surroundings damage metric (contact force / swept volume / landing constraint) | not covered (no surroundings model) |
| Severe impact, balance + prepare loss reduction, never damage surroundings | 4-5 | stepping + Stage 5 + damage metric | fall records only |
| Single-leg hop, walking, two-leg jump | 4 | displacement, flight phase | not covered |
| Quadruped crawl, one-arm crawl | 4+ | upper-body control | not covered |
| Obstacle course: reach goal avoiding obstacles; then train avoidance | cortex+perception | navigation, obstacle sensing | not covered |

Impact grading DRAFT (awaiting user confirmation, not a standard):
light <= 25 N for <=0.2 s (impulse <=5 N.s); medium 25-75 N or
sustained <=50 N 2 s; severe >75 N, impulse >20 N.s, or capture
point driven beyond support polygon. Surroundings-damage draft
metric: peak contact force on non-ground objects + swept volume of
limbs outside a safety cylinder + landing point inside allowed zone.

## Impact grading (user-defined 2026-12-29, replaces draft above)
Grading is relative to body mass and measured thresholds, not
absolute newtons. Per posture/direction measure F_fixed (topple
threshold with no stepping/no extra action) and F_action (recovery
threshold with stepping/actions allowed): light < F_fixed, medium
F_fixed..F_action, severe > F_action. User example: 100-jin robot,
F_fixed=20 jin-force (~98 N, 20% body weight), F_action=50
jin-force (~245 N, 50%); 1 jin-force = 4.9 N. G1 = 33.34 kg
(~66.7 jin). Record force, duration, impulse, direction, application
point; grade primarily by impulse at measured topple threshold,
peak force secondary (to validate). Current spinal envelope
75/50/75/150 N (0.2 s, +x/-x/+y/-y) is an initial F_fixed reference
for standing only; remeasure per posture/direction.

## Surroundings protection (user-defined)
Protected: people, animals, valuables (cortex declares what is
valuable in advance). Other objects need not be protected and may
be used for support (lean on wall/object). Interface requirement:
cortex constraint channel carries protected-object info (class,
position, no-contact / force limit); middle/spinal layers enforce
contact constraints. Perception/semantic labelling is cortex/future
work; sim may use labelled obstacles to verify constraint logic —
no real perception is claimed.
