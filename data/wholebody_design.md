# Whole-body (29 DOF) design — upper body released 2026-12-29

com_v1 legs-only model = trunk baseline / transplant source.
Heavy work serial: design/code prep during com_v1 training; whole-
body data collection + retrain after com_v1 audit conclusion.

## Interface draft (append/versioned, extensible)
Input 184: proprio q/qdot/tau 29x3=87 (legs12+waist3+arms14),
vestibular 12, foot contact 8, hand contact 8 (Fz/contact/CoP L/R),
target 6, CoM 7, target posture 3, efference copy 53.
Inverse 53: synergy 16 (legs 8 + waist 2 + arms 6), stiffness 16,
damping 16, CPG phase 1, foot placement 2, hand placement 2.
Forward 84: q29 qdot29 rpy3 ang3 lin3 foot Fz2/CoP4, hand Fz2/CoP4,
CoM 5. Support mode encoding extends: 0 double foot, ±1 single
foot, 2 quadruped, 3 hands, 4 one-arm, ... (append-only enum;
continuous desired-CoM remains primary, category auxiliary).
Protected-object constraint channel (cortex): class, position,
no-contact/force limit per object; non-protected objects may be
used as support. Perception/semantics = cortex, not claimed here.

## Spinal / mapping changes needed
- sim/g1_sim whole-body mode: waist/arms no longer held home;
  synergy matrix 16 -> 29 joints (fixed anatomical, option a);
  PD gains per joint group incl. arms; torque limits per MJCF
  (knee 139 Nm sim value still capped before hardware).
- Spinal balance: support polygon from active contacts (feet and/or
  hands), capture-point ankle+hip+arm strategies; support_weights
  generalise to N contacts.
- Hand contact geoms + CoP in obs; hand placement correction.

## Curriculum (stage-mapped)
Stage 3: arm babbling in place, quadruped support, handstand
progression (wall-assisted approx first), one-arm support.
Stage 4: walking, single-leg hop, two-leg jump, quadruped crawl,
one-arm crawl. Stage 5 concurrent with 4 after its training:
step+crouch+prepare loss-reduction; protected objects zero damage.
Obstacle navigation = cortex+perception, after locomotion items.

## Acceptance protocol (user-defined)
Each acceptance item: 100 trials, >=90 successes = pass.
Protected-object (people/animals/valuables) damage in any trial =
hard fail for that item regardless of rate. Impact items graded by
measured F_fixed/F_action per posture/direction (see
com_v1_design_acceptance.md). If repeated optimisation rounds still
fail an item, stop and report to user with evidence instead of
tuning indefinitely. Collaboration: Muse78 invited to co-train
(division of labour / compute on gone laien side TBD); user may
add another person.

## Balance-posture definitions (user, 2026-12-31)
Balance training on N supporting body parts splits into two kinds:
1. Optimal balance posture: N body parts support on the ground,
   all other parts contact neither ground nor other objects, and
   the whole robot maintains balance at extremely small / minimal
   power. Criterion is minimal holding power under that support
   set, not merely not falling — training fitness and acceptance
   must score power/energy (e.g. sum |tau*qdot| and/or torque
   effort) alongside stability margin, and collection must store
   per-joint torque and velocity so power is computable offline.
2. Specified balance posture: balance maintained with prescribed /
   designated limbs in a prescribed posture. The final acceptance
   fixed postures (two-leg, single-leg, horse stance, four-limb
   support, handstand) are specified-posture instances; locomotion
   items are their dynamic counterparts.
Interface implication: the cortex target must be able to express
both modes — "optimise power under this support set" vs "hold this
designated posture" — not only target CoM/support mode.

### Adopted implementation (Muse78 review, accepted by user 2026-12-31)
- Holding power = hybrid electrical proxy, reported as two terms:
  static sum (tau/tau_rated)^2 per joint (mechanical power is ~0
  when still and would reward large static torque), plus positive
  mechanical work sum max(tau*qdot,0); negative work not credited
  unless drive regeneration is established. Collection storage
  must include per-joint torque, angular velocity, and the motor
  rated-torque/constant table.
- Minimum power is constraint/lexicographic optimisation, not a
  weighted sum: stability hard constraints first (margin floor
  as a distribution requirement, prescribed disturbance recovery,
  torque-saturation headroom); power minimised only within them,
  power reward capped.
- Interface: mode one-hot (optimal-power vs specified-posture),
  support-set mask, continuous power weight lambda + margin floor;
  specified mode adds reference synergy/key-joint targets with
  per-item tolerance weights. Optimal-mode comparisons fixed to
  same support set and CoM height/orientation constraints.
- Optimal-posture acceptance: 100 trials >=90% survival/recovery
  AND margin distribution >= floor AND mean holding power vs a
  static-optimisation lower bound for that support set (e.g.
  <=1.2x), measured under a prescribed disturbance sequence;
  spinal-baseline power reported as reference only, not criterion.
