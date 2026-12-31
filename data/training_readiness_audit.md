# Training-readiness audit — 2026-12-13

Scope: branch-independent checks before any Stage-1 training run. This
audit does not touch the four pending decisions (action mapping a/b/c,
forward-head action conditioning, body-frame package incl. yaw, example
biped vs G1) and does not change 89/66 semantics, data, or v2. Script:
`scripts/audit_training_readiness.py` (NumPy only, rerunnable).

## Fixed in this pass

### 1. Constant target dims made the normaliser explosive
Babbling holds the main-brain target constant (obs 56:60 = vx 0.5,
vy 0, yaw rate 0, height 0.75; fitted std exactly 0). `Normalizer`
floored std at 1e-6, so at run time a routine target change normalised
to vx 0.6 → z +100000, vx 0 → z −500000, height 0.80 → z +50000. The
first time the main brain changed its mind, the model input would be
garbage regardless of training quality.

Fix: `Normalizer` takes a physical `std_floor` (scalar or per-dim);
`train.py` fits the obs normaliser with target-slice floors
vx 0.25 m/s, vy 0.15 m/s, yaw rate 0.20 rad/s, height 0.05 m,
gait sin/cos 0.10 (other dims 1e-3). Same changes now give z 0.40 /
−2.0 / 0.67 / 0.50 / 1.00. Inference also clips normalised obs to
±10 as a spike guard. Note the floors only prevent explosion; they do
not teach target response — that still needs varied targets in data
(see re-collection note below).

### 2. Inference validation gaps (`robot_control/inference.py`)
- `LIMITS` (q/qdot/tau hard ranges) existed but was never applied:
  finite but wild sensor values reached the model. Now out-of-range
  ticks are invalid ticks (alpha decays, baseline returned).
- After a timeout/invalid/illegal tick, the stored forward prediction
  was compared against the next valid state, i.e. across a time gap.
  It is now cleared on any fault tick.
- An invalid spinal baseline (wrong shape / NaN) was returned as-is;
  it is now sanitised to a finite in-bounds action (neutral if
  unusable), and the fused action is clipped to the bounded ranges.
- Default veto's NaN fill (0.5) put CPG phase / foot placement outside
  their ±0.05 / ±0.1 ranges; now fills with the neutral action.
- Added `initial_alpha` / `alpha_cap` parameters (defaults 1.0/1.0,
  behaviour unchanged) so TRAINING_PLAN Stage 5 caps (0 → 0.3 → 0.6 →
  1.0, shadow = 0) are a session setting, not a code edit.
- Smoke test's "wild observation" now stays inside hard ranges so it
  still exercises the prediction-error path instead of the new
  invalid-tick path.

### 3. Training loop never evaluated the held-out split
`train.py` loaded the episode-wise val split and never used it; the
checkpoint was overwritten every epoch (last, not best) and did not
contain optimiser state despite the module docstring. Now: val
forward/inverse RMSE printed every epoch, best-by-val-forward-RMSE
checkpoint saved alongside (`*_best.pt`), optimiser state and val
metrics stored in the checkpoint. Mock mode now also uses its tail
split as val instead of discarding it.

### 4. Window stride is now configurable
`ControlDataset(..., stride=...)` and optional `training.stride` in
config; default preserves non-overlapping windows. See finding 5 for
why the default matters.

## Found, not fixed (needs a decision or a torch env to verify)

### 5. Steps/epoch and zero-hidden window starts
On v2's train split (26,884 ticks / 32 episodes), full config
(seq_len 64, batch 64, 10 epochs) is 403 non-overlapping windows =
**7 optimiser steps/epoch, 70 total**. "Epochs" is the wrong unit at
this data scale; define Stage-1 training by optimiser steps. Stride 8
gives 3,123 windows / 49 steps per epoch; stride 1 gives 24,868 /
389 — but overlapping windows are highly correlated, so stride alone
is not free data.

Separately, only 32/403 windows start at an episode's first tick; the
rest start mid-gait with zero recurrent hidden state, yet the loss
covers all 64 ticks including the first ones where the state cannot
know the gait phase from history (obs does carry target gait sin/cos,
which partly compensates). Inference, by contrast, carries hidden
state continuously. Fix candidates, to land with the forward-head
change and verify in a torch env: burn-in loss masking (e.g. first
8–16 ticks), or stateful truncated-BPTT loading. Not implemented here
because it changes loss semantics and cannot be run-tested in this
environment (no torch).

### 6. Timeout returns pure baseline in one tick
On timeout/invalid/illegal ticks, `step()` returns the spinal baseline
immediately while alpha has only decayed to ~0.94 after one tick. That
is a hard action jump, in tension with the design's "no hard
switchover, alpha decays smoothly" — unless it is intended as a safety
override, in which case the design draft should say so explicitly.
Left unchanged: this is a design choice for the user, not a bug fix.
Related: hidden state is not advanced during a timeout gap, so the
first post-gap tick runs on stale recurrent state.

### 7. Data scale vs diversity
v2 totals 32,835 ticks = **65.7 s**. Collection is cheap: a 2-episode
pilot (1,743 ticks) took ~0.95 s including startup in this environment
(2026-12-13), so 40 episodes ≈ 20 s and 400 ≈ 3 min at the same
settings. When re-collection happens (required under action-mapping
option a and/or the G1 branch), scale and vary rather than repeat:
more episodes, per-episode varied main-brain targets (with the std
floors above, varied labels are safe; for forward-only Stage 1 they
also teach target-independence of dynamics), varied initial pose /
velocity, and eventually pushes. Same-distribution episodes alone
will mostly re-teach the one forward-pitch fall mode (36/40 in v2).

### 8. G1 model availability (for the pending fork)
Public MuJoCo Menagerie `unitree_g1` is a 29-DOF model (6 per leg,
3 waist, 7 per arm), BSD-3-Clause per secondary sources — not the
23-DOF base configuration the earlier provisional 152/118 full-body
dims assumed. Legs-only control still keeps 89 in / 66 out, but the
waist/arms must be held by the spinal layer and their mass is part of
the body the cerebellum learns; it is not equivalent to the example
biped. One secondary source also reports the MJCF knee limit (139 N·m)
above Unitree's stated 90/120 N·m; verify against the primary model
before using any torque number. Sources (secondary, unverified):
https://www.basltion.com/docs ,
https://hub.stabilarity.com/how-long-can-a-humanoid-robot-hold-a-box-joint-torque-motor-heat-and-battery-limits-on-five-open-robot-models/

## Verification limits
No torch in this environment: changed Python files pass `py_compile`;
the std-floor arithmetic and all audit numbers were checked with NumPy
on v2; the collection pilot ran in the MuJoCo venv. Training, smoke
test, and inference behaviour still await a torch environment — same
limitation as the 2026-12-12 fixes.
