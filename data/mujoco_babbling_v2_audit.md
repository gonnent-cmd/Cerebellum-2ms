# MuJoCo babbling data v2 — gait-sign fix and re-collection, 2026-12-11

Follow-up to `mujoco_babbling_audit.md`. The three fixes that do not
depend on the robot-type decision (example biped vs Unitree G1) were
done in Muse's environment; no training was run (no torch here) and
the robot-type choice is still the user's.

## Root cause of the backwards gait (now checked, not guessed)

- The biped faces **+x**: foot geometry in `sim/biped12.xml` is offset
  +0.02 m in x with the long axis along x (toe forward). Forward is
  not −x.
- `hip_pitch` axis is +y, so a positive hip angle swings the leg
  backwards (−x). The old spinal CPG applied one generic pattern,
  `AMP * sin(phase + j*0.5)`, to every joint, which propelled the
  body backwards: neutral action, 5 seeds, vx ≈ −0.53 m/s, episodes
  ≈396 ticks, ending pitch ≈ −0.61 rad (leaning/falling backwards,
  not forwards as the first audit phrased it).
- Simply reversing the CPG phase direction did **not** fix it
  (vx ≈ −0.40 m/s, ≈340 ticks). Flipping all pitch amplitudes gave
  only a transient forward motion (net vx ≈ 0 over full episodes).
- Fix in `sim/mujoco_sim.py`: anatomical pitch pattern — hip
  `−0.20·sin(phase)`, knee `0.70·max(0, sin(phase))` (flexes only in
  that leg's swing half-cycle), ankle `−0.7·(hip+knee)` to keep the
  foot roughly flat; legs in antiphase. Neutral action, 10 seeds:
  vx ≈ +0.44 m/s, episodes ≈811 ticks, ending in a forward pitch
  fall. Still an untuned open-loop baseline, not a balance claim.

## Other audit fixes applied

- `scripts/collect_mujoco_data.py` now saves `episode_lengths` in the
  .npz, and `ControlDataset` (`robot_control/data.py`) accepts it and
  builds windows fully inside episodes (legacy behaviour kept when
  omitted, for mock data). Syntax-checked with py_compile; the
  window logic was verified in NumPy (492 windows of 64, 0 crossing).
  The torch smoke test still awaits a torch environment.
- Babbling widened (audit finding 3): target noise σ 0.3→0.45,
  CPG-phase σ 0.01→0.025, foot-placement σ 0.03→0.06, low-pass
  0.92→0.85.

## v2 collection (`data/mujoco_babbling_v2.npz`, 18 MB)

40 episodes, max 1000 ticks, seed 0, babbling policy:
obs (32835, 89), action (32835, 27), next_state (32835, 39),
episode_lengths sum = 32835. No non-finite values.

| Metric | v1 | v2 |
|---|---|---|
| vx mean (target +0.5) | −0.481 m/s | **+0.414 m/s** |
| ticks with vx > 0 | 0.5% | **92.1%** |
| episode length mean | 409 | 821 (538–1000, 36/40 falls) |
| synergy range | 0.26–0.77 | 0.13–0.90 |
| CPG phase range | ±0.008 | −0.028…+0.031 |
| foot placement range | ±0.023 m | −0.075…+0.070 m |
| foot Fz max (L/R) | 1169 / 862 N | 896 / 827 N (still heavy-tailed, p99 L 623 N) |

## Remaining limitations — read before training

1. **Target still constant** (vx 0.5, height 0.75). Deliberate for
   now: randomising the target label without target-conditioned
   behaviour would teach the inverse head to ignore the target.
   Varied targets need the gait/teacher to actually respond to the
   target (e.g. CPG frequency/amplitude scaled by target vx) first.
2. **Yaw drifts** to ±1.04 rad within episodes, and obs lin_vel is
   world-frame (`qvel[0:3]`), so late-episode vx is not purely
   body-forward velocity. A body-frame velocity transform is a
   candidate fix before training; it changes obs semantics, so it
   was left for an explicit decision rather than done silently.
3. Falls are still mostly one mode, now forward pitch (end pitch
   mean +0.47 rad; 4 episodes hit the 1000-tick cap).
4. Fz impact spikes remain; keep the audit's advice to report
   forward RMSE with/without the top 1% of |Fz| ticks.

## What this changes for the open decision

The example-biped branch is no longer blocked on the sign fix: v2 is
a sign-correct, episode-aware dataset ready for a small-config
training run once a torch environment exists. The G1 branch is
unchanged in cost (legs-only keeps 89-in/66-out; data must still be
re-collected on the G1 body, but the fixed pipeline carries over).
