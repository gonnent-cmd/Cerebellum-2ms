"""Mock simulator: CPG-driven biped dynamics sketch (NOT a physics engine).

Implements the Simulator protocol with the same 89-dim observation /
27-dim action layout as the real system, so data collection, training
and evaluation can run end to end with no external dependency.

Dynamics (deliberately simple, documented in the code):
  * gait phase advances at ~1.2 Hz, modulated by the CPG phase action;
  * joint angles follow the CPG sinusoid plus the synergy correction;
  * joint velocities / torques are derived from the angles;
  * foot contact alternates with gait phase; a fall is simulated if
    |roll| or |pitch| exceeds a threshold (then done=True).
Reward: velocity tracking (target vx) - energy (sum |tau|) - fall penalty.
Obs semantics: body-frame lin_vel/accel, yaw zeroed (2026-12-13 package).
"""
from __future__ import annotations

import numpy as np


class MockBipedSim:
    def __init__(self, seed: int = 0, max_steps: int = 500):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.step_count = 0
        self.phase = 0.0
        self.q = np.zeros(12, dtype=np.float32)
        self.qdot = np.zeros(12, dtype=np.float32)
        self.tau = np.zeros(12, dtype=np.float32)
        self.target_vx = 0.5

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.phase = 0.0
        self.q = 0.05 * self.rng.standard_normal(12).astype(np.float32)
        self.qdot = np.zeros(12, dtype=np.float32)
        self.tau = np.zeros(12, dtype=np.float32)
        return self._obs(np.zeros(27, dtype=np.float32))

    def _obs(self, prev_action: np.ndarray) -> np.ndarray:
        rpy = np.array([0.03 * np.sin(self.phase), 0.04 * np.sin(self.phase + 0.7), 0.0], dtype=np.float32)
        lin_vel = np.array([self.target_vx, 0.0, 0.02 * np.sin(self.phase)], dtype=np.float32)
        ang_vel = np.array([0.05 * np.sin(self.phase), 0.05 * np.cos(self.phase), 0.0], dtype=np.float32)
        accel = np.array([0.2 * np.sin(self.phase), 0.2 * np.cos(self.phase), 9.81], dtype=np.float32)
        contact_l = 1.0 if np.sin(self.phase) > 0 else 0.0
        foot = np.array([400.0 * contact_l, 400.0 * (1 - contact_l), contact_l, 1 - contact_l,
                         0.05 * np.sin(self.phase), 0.02 * np.cos(self.phase),
                         0.05 * np.sin(self.phase + np.pi), 0.02 * np.cos(self.phase + np.pi)],
                        dtype=np.float32)
        target = np.array([self.target_vx, 0.0, 0.0, 0.75, np.sin(self.phase), np.cos(self.phase)],
                          dtype=np.float32)
        return np.concatenate([self.q, self.qdot, self.tau, rpy, lin_vel, ang_vel, accel,
                               foot, target, prev_action]).astype(np.float32)

    def step(self, action: np.ndarray):
        assert action.shape == (27,)
        self.step_count += 1
        dt = 0.002
        # CPG phase advance, modulated by the model's phase increment.
        self.phase += 2 * np.pi * 1.2 * dt + float(action[24])
        synergy = action[0:8]
        # Fixed full-rank anatomical spinal mapping (option a, 2026-12-13).
        from sim.spinal_mapping import synergy_to_joint_corr
        joint_corr = synergy_to_joint_corr(synergy)
        q_target = 0.35 * np.sin(self.phase + np.arange(12) * 0.5) + joint_corr
        self.qdot = (q_target - self.q) / dt * 0.1
        self.q = self.q + self.qdot * dt
        self.tau = (8.0 * self.q + 0.8 * self.qdot).astype(np.float32)
        obs = self._obs(action)
        roll, pitch = float(obs[36]), float(obs[37])
        fallen = abs(roll) > 0.6 or abs(pitch) > 0.6
        reward = -abs(float(obs[39]) - self.target_vx) - 0.001 * float(np.sum(np.abs(self.tau)))
        if fallen:
            reward -= 10.0
        done = fallen or self.step_count >= self.max_steps
        return obs, reward, done, {"prediction_error": 0.0, "fallen": fallen}
