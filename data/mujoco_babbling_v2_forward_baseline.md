# v2 forward-model baseline + body-frame check, 2026-12-12

NumPy-only analysis of `mujoco_babbling_v2.npz` (no torch in this
environment). Reproduce with
`python3 scripts/analyze_v2_forward_baseline.py`.
The v2 file itself was not modified. Both findings apply to either
branch of the open decision (small config on the example biped, or a
Unitree G1 config with re-collection), because both are about the
scaffold / observation semantics, not the body.

## 1. The forward head never sees the action about to be issued

In `robot_control/model.py`, `forward_pred = forward_head(state)` and
`inverse_raw = inverse_head(state)` both read only the shared trunk
state from obs. Obs contains the *previous* action as efference copy
(62:89), but not the current one.

That is defensible only in the narrow case where the forward head
predicts the consequence of the model's own deterministic inverse
action, which the trunk could in principle encode implicitly. It breaks
in three situations the design explicitly wants:

- **Training on external behaviour** — motor babbling, a teacher, or
  per-body adaptation data, where the issued action is not the inverse
  head's output. The forward head then learns an average over unknown
  actions.
- **Spinal veto / α blending** — the issued action is modified after
  the inverse head. Prediction error then measures the veto, not body
  misunderstanding, and feeding it into the α health signal can decay α
  further precisely when the spinal layer intervened.
- **What-if prediction** — comparing candidate actions before issuing
  one is impossible without action conditioning.

Biomimetically, the missing input is the efference copy of the
*actually issued* (post-veto, post-blend) command.

### Measured cost (ridge regression, held-out episodes)

One-tick (2 ms) prediction of the 39-dim next state; train 32 episodes
(26,884 ticks), test every 5th episode (8 episodes, 5,951 ticks).
Normalised RMSE (per-dimension, by train std):

| Model | Overall | q | qdot | rpy | ang_vel | lin_vel | Fz | CoP |
|---|---|---|---|---|---|---|---|---|
| Persistence (next = current) | 0.2555 | 0.0326 | 0.3910 | 0.0083 | 0.0975 | 0.0236 | 0.3542 | 0.3235 |
| Ridge, obs only (scaffold-equivalent inputs) | 0.2262 | 0.0112 | 0.3389 | 0.0016 | 0.0735 | 0.0119 | 0.3264 | 0.3109 |
| Ridge, obs + current action | **0.1560** | 0.0054 | **0.1773** | 0.0016 | **0.0294** | 0.0108 | 0.3203 | 0.3015 |

Adding the current action cuts overall normalised RMSE by ~31%
(0.226 → 0.156) and qdot error roughly in half, even though the
babbling action is already strongly autocorrelated with the previous
action in obs (mean per-dim correlation ≈ 0.82), which flatters the
obs-only variant. A linear model already beats persistence by ~39%
with action conditioning, so v2 is learnable as forward-model data;
this is a floor, not a claim about the full recurrent model.

Contact terms stay hard either way (Fz ≈ 0.32, CoP ≈ 0.30 normalised):
contact is near-discontinuous at 2 ms. If the α health signal uses a
single pooled prediction error, it will be dominated by contact noise
and impact ticks; per-group errors (and the audit's top-1% |Fz|
exclusion) should feed α instead.

### Proposed change (not yet applied)

Condition the forward head on the issued action, e.g.
`forward_head = MLP(state_dim + 27 -> forward_dim)` taking the bounded
action actually sent to the spinal layer. Training uses the recorded
action; inference runs the inverse head first, applies α blending /
veto bookkeeping, then predicts with the issued action — still one
extra small matrix multiply inside the 2 ms budget, parameter cost
negligible at 100M scale. Input/output dimensions seen by the main
brain and spinal layer do not change (89 in / 66 out); only the
internal wiring does. This should be settled **before** the first real
training run on either branch, since it changes what the forward head
and the α signal mean.

## 2. Body-frame velocity can be derived offline — no re-collection

The v2 audit left world-frame `lin_vel` (obs 39:42) as an open
decision because converting changes obs semantics. The conversion
itself needs no new data: obs stores rpy (36:39) and `next_state`
stores rpy_next (24:27) + lin_vel_next (30:33), so
`v_body = R(rpy)^T v_world` is computable for every tick, in both obs
and the forward target. A derived `v2b` file could be written without
touching v2, and the choice stays reversible.

How much it matters: mean vx barely moves (+0.414 world → +0.417 body
m/s), but per-tick |body vx − world vx| averages 0.057 m/s (p90
0.146), rising to 0.126 m/s in the last third of episodes where
|yaw| averages 0.34 rad (max 1.04; |yaw| > 0.3 on 22.3% of ticks).
Against a 0.5 m/s target, late-episode world vx misstates body-forward
speed by ~25% on a typical tick. Since the main-brain target vx is a
body-forward command, body-frame velocity is the consistent semantics;
the decision is now only about semantics, not cost.

Caveat before converting anything else: `base_accel` (45:48) is also
built in world frame in `sim/mujoco_sim.py` and would need the same
rotation for consistency; the frame of `base_ang_vel` (42:45, MuJoCo
freejoint qvel) should be verified before assuming it needs one.

## What remains undecided

- Approve action-conditioning the forward head (above) before training.
- Approve body-frame velocity semantics; if yes, a derived v2b dataset
  can be generated from v2 in minutes, no re-collection.
- The existing fork is unchanged: small config on example-biped v2
  (once a torch environment exists) vs Unitree G1 config + re-collect
  with the fixed pipeline. Neither finding above picks a side.
