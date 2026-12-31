"""Spinal balance controller: capture-point ankle + hip strategy.

Stage 2 algorithm optimisation (2026-12-13). The plain PD hold
recovers from only ~50 N (0.2 s torso push) on the G1 and fails
backward at 50 N. This controller adds, inside the spinal layer:

  * Ankle strategy: shift the centre of pressure toward the capture
    point xi = com_xy + com_vel / omega (omega = sqrt(g / h_com)) by
    offsetting ankle pitch/roll targets. Desired CoP is clamped to
    the support polygon, so the ankle never asks for impossible CoP.
  * Hip strategy: when the capture point leaves the support polygon
    (ankle saturated), offset hip pitch/roll targets to generate
    angular momentum that decelerates the fall.
  * CoM home shifted +0.03 m forward of nominal: the heel-side
    support margin (0.058 m) is the smallest, so standing slightly
    forward trades surplus toe margin for backward-push margin.
    Crouch gain exists but measured harmful; default 0.

Tuned defaults (2026-12-13 sweep, data/stage2_g1_balance_sweep.md):
ankle 2.0, ankle_roll 0.5, hip -3.0, com_home_x 0.033 ->
envelope +x 75 / -x 50 / +y 75 / -y 150 N vs PD-only baseline
50 / 0 / 75 / 75 N (0.2 s torso push).

Sign conventions (G1, verified in Stage 1 probing): hip_pitch axis
+y, positive swings leg backward; ankle_pitch positive is
dorsiflexion (toe up); hip_roll positive abducts the left leg and
adducts the right. Offsets are returned in obs joint order
[hip_roll, hip_pitch, hip_yaw, knee, ankle_pitch, ankle_roll] x2.

This is a classical spinal reflex layer, not the learned model: it
runs whether or not the cerebellar model is trusted (alpha), and the
model's corrections add on top through the action.
"""
from __future__ import annotations

import numpy as np

# G1 support polygon (Stage 1 profile) and nominal CoM.
SUPPORT = np.array([[-0.055, 0.125], [-0.1535, 0.1535]])  # x, y ranges
COM_HOME = np.array([0.0033, 0.0])
COM_HEIGHT = 0.692


class SpinalBalance:
    def __init__(self, ankle_gain=2.0, hip_gain=-3.0, crouch_gain=0.0,
                 max_ankle_offset=0.35, max_hip_offset=0.5,
                 ankle_roll_gain=0.5, com_home_x=0.033):
        self.ankle_gain = ankle_gain      # rad ankle offset per m CoP error
        self.ankle_roll_gain = ankle_gain if ankle_roll_gain is None else ankle_roll_gain
        self.com_home = np.array([com_home_x, 0.0])
        self.hip_gain = hip_gain          # rad hip offset per m CP overflow
        self.crouch_gain = crouch_gain    # rad knee flexion per m CP error
        self.max_ankle_offset = max_ankle_offset
        self.max_hip_offset = max_hip_offset
        self.omega = np.sqrt(9.81 / COM_HEIGHT)

    def offsets(self, com_xy, com_vel_xy):
        """com_xy, com_vel_xy: world-frame (feet planted, yaw ~0).
        Returns (12,) joint target offsets in obs joint order."""
        com_xy = np.asarray(com_xy, dtype=np.float64)
        com_vel_xy = np.asarray(com_vel_xy, dtype=np.float64)
        xi = com_xy + com_vel_xy / self.omega          # capture point
        cop_des = np.clip(xi, SUPPORT[:, 0], SUPPORT[:, 1])
        overflow = xi - cop_des                        # beyond support
        cop_err = cop_des - self.com_home                   # shift from home

        # Ankle sign verified experimentally on the G1 sim
        # (2026-12-13): the naive plantarflexion sign is positive
        # feedback through the PD position target; this sign is
        # stabilising. CoP left (+y): ankle_roll offsets mirror.
        ankle_pitch = np.clip(self.ankle_gain * cop_err[0],
                              -self.max_ankle_offset, self.max_ankle_offset)
        ankle_roll_mag = np.clip(self.ankle_roll_gain * cop_err[1],
                                 -self.max_ankle_offset, self.max_ankle_offset)
        # Hip: capture point forward of support -> flex hips forward
        # (hip_pitch negative swings legs back / trunk forward torque);
        # sign verified by sweep. Roll mirrors per leg.
        hip_pitch = np.clip(-self.hip_gain * overflow[0],
                            -self.max_hip_offset, self.max_hip_offset)
        hip_roll_mag = np.clip(self.hip_gain * overflow[1],
                               -self.max_hip_offset, self.max_hip_offset)
        crouch = self.crouch_gain * float(np.linalg.norm(xi - self.com_home))

        out = np.zeros(12, dtype=np.float32)
        for leg in range(2):
            b = leg * 6
            mirror = 1.0 if leg == 0 else -1.0
            out[b + 0] = mirror * hip_roll_mag       # hip_roll
            out[b + 1] = hip_pitch                   # hip_pitch
            out[b + 3] = crouch                      # knee flexion
            out[b + 4] = ankle_pitch                 # ankle_pitch
            out[b + 5] = mirror * ankle_roll_mag     # ankle_roll
        return out
