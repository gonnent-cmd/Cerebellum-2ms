# Action-space audit, 2026-12-12

Follow-up to the forward-head / body-frame findings, checking the other
half of the interface: what the 27-dim inverse action actually does in
the simulator, and what its training loss actually measures. Reproduce
with `.venv-mujoco/bin/python scripts/audit_action_space.py`. Applies to
both branches (example biped / Unitree G1): it is about the action
semantics and training wiring, not the body. The unambiguous bug
(finding 3) and the missing real-data training path (finding 4) are
fixed; the mapping collapse (findings 1–2) is a design decision and is
NOT changed, because changing it changes action→dynamics semantics and
invalidates v2 as collected.

## 1. The 8 synergies reach the joints through only 2 directions

The spinal synergy mixing matrix is `sin(i*0.8 + j*0.5)` (12×8, in
`sim/mujoco_sim.py` and `sim/mock_sim.py`). By the sine addition formula
this is `sin(0.8i)cos(0.5j) + cos(0.8i)sin(0.5j)` — an outer-product sum
of two terms, so its rank is exactly **2** (singular values 5.31, 4.43,
then 0 to machine precision). Six of the eight synergy dimensions lie
in the null space: perturbing them changes no joint target at all
(verified: null-space perturbations give joint effect < 1e-14).

Note the model also carries a learned `synergy_map` (8→12, full rank by
random init) in `robot_control/model.py`, but nothing uses it: training
has no loss on it, inference returns the 27-dim action, and the sim's
spinal layer applies the fixed rank-2 matrix. So as wired, the
"8 synergies" are 2 effective control directions plus 6 dead dims the
inverse head must still output and the forward head must still read as
efference copy.

## 2. Stiffness/damping: only the mean of 8 dims does anything

MuJoCo PD gains are `kp = 120 + 180*mean(stiffness)`,
`kd = 6 + 10*mean(damping)`. The other 7 directions in each group are
invisible to dynamics: on v2, 87% of stiffness variance and 87% of
damping variance sits in deviations from the mean that the sim never
sees. Foot placement (2) and CPG phase (1) act as labelled.

**Effective action dimensionality in sim: 2 (synergy) + 1 + 1 + 1 + 2
= 7 of 27.** Babbling explores all 27 dims, but the body only responds
to 7 combinations — so v2 cannot teach the forward model what the other
20 dims do (they do nothing), and an inverse head trained on it spends
most of its output capacity on dims with no consequence. This is the
same class of problem as the gait-sign and frame findings: the data is
fine, the semantics are narrower than the interface claims.

## 3. Inverse loss compared bounded actions to z-scored targets (FIXED)

`train.py` z-scored the action targets while `bound_inverse_action`
outputs bounded physical values (synergy 0–1, stiffness 0.5–2.0, …).
On v2 statistics, a *perfect* action scored inverse RMSE **1.277**
against the z-scored target; predicting the dataset mean scored 1.348.
The loss was dominated by the scale mismatch, pushed sigmoid/tanh
outputs toward saturation chasing unreachable z-values (±4), and made
the Stage-2 gate "inverse RMSE < 0.15 (normalised)" unmeasurable.
Fixed: action targets stay physical, loss is
`MSE((inv − action)/action_std)` in `train.py`, `eval.py`, and the
smoke test. Perfect action now scores 0, dataset mean scores 1.0.

## 4. There was no path to train on collected data (FIXED)

`train.py` main() always generated mock data; the .npz layout,
`episode_lengths`, and episode-safe windows existed but nothing loaded
a real collection. Added `--data <file.npz>`: split by episode (every
5th held out, 32 train / 8 val on v2, matching the forward-baseline
script), normalisers fit on train episodes only. Still no torch in
this environment, so this is py_compile-verified only, not run.

## 5. Inverse loss on babbling mostly rewards copying the efference copy

Babbling actions are a low-pass random walk (0.85·prev + 0.15·noise)
and obs contains the previous action. Copying it predicts the current
action at physical RMSE 0.056 vs 0.103 for predicting the mean
(per-dim corr 0.85). So joint forward+inverse training on babbling
data (both config weights are 1.0) teaches the inverse head to echo
exploration noise, not desired-state control. TRAINING_PLAN.md already
says Stage 1 is forward-head only and Stage 2 inverse imitates a
teacher — the configs just don't encode it. For a Stage-1 run set
`training.inverse_loss_weight: 0`.

## Decision needed (bundles with the three pending)

How should the 27-dim action map to the body? Options, all keeping the
89/66 external interface except (c):

- **(a) Fix the spinal mapping (recommended):** replace the rank-2
  sine matrix with a fixed, full-rank, anatomically defined 8-synergy
  matrix in the spinal layer (deterministic, auditable, α=0 baseline
  unchanged in spirit), and map the 8 stiffness / 8 damping dims to
  joint groups (e.g. per leg: hip, knee, ankle, roll) instead of a
  global mean. Cost: action→dynamics semantics change, so babbling
  must be re-collected on whichever body is chosen — cheap now,
  wasted work if done after a first training run. If G1 is chosen,
  collection happens there anyway and this fix is free.
- **(b) Use the model's learned `synergy_map`** as the spinal mapping:
  full rank, but the spinal baseline then depends on learned weights,
  which cuts against the generic-spinal / per-body-cerebellum split
  and needs its own training signal and safety review.
- **(c) Shrink the action to the 7 effective channels:** honest but
  changes the 89/66 interface (efference copy and inverse head shrink)
  and abandons the 8-synergy design.

Nothing in findings 1–2 or 5 has been changed in code or data; v2 is
untouched. Findings 3–4 are fixed and verified as far as this
environment allows (numpy audit + py_compile; no torch to run training
or the smoke test).
