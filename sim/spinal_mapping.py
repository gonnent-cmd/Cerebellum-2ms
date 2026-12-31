"""Spinal action mapping, option (a) approved 2026-12-13.

Replaces the rank-2 sine mixing matrix (data/action_space_audit.md:
8 synergies reached the joints through only 2 directions, stiffness/
damping only through their means; 7 of 27 action dims effective).

Joint order (obs q/qdot/tau, both legs):
  per leg [hip_roll, hip_pitch, hip_yaw, knee, ankle_pitch, ankle_roll]

Synergies (8 = 4 per leg), fixed and anatomical, full rank:
  per leg [swing, stance, abduction, rotation]
    swing:     hip flexes forward (-pitch), knee flexes, ankle compensates
    stance:    hip extends, knee extends, ankle pushes
    abduction: hip rolls out, ankle roll compensates to keep foot flat
    rotation:  hip yaw
  Sign convention matches the MuJoCo bodies used here (hip_pitch axis
  +y, positive = leg swings backward; knee positive = flexion).
  Verify per body in Stage 1 probing before trusting signs on new
  hardware.

Stiffness/damping groups (8 = 4 per leg), each joint in exactly one:
  per leg [hip_pitch, hip_roll+yaw, knee, ankle_pitch+roll]
"""
from __future__ import annotations

import numpy as np

# rows: 12 joints; cols: 8 synergies. Units: rad per unit synergy
# deviation from neutral 0.5 (so full deflection +-0.5 gives half the
# entry). Magnitudes keep joint corrections in the +-0.3 rad range.
_LEG = np.array([
    # swing stance abduct rotate   joint
    [0.00,  0.00,  0.50,  0.00],   # hip_roll
    [-0.70, 0.60,  0.00,  0.00],   # hip_pitch
    [0.00,  0.00,  0.00,  0.50],   # hip_yaw
    [0.90, -0.50,  0.00,  0.00],   # knee
    [-0.50, 0.60,  0.00,  0.00],   # ankle_pitch
    [0.00,  0.00, -0.40,  0.00],   # ankle_roll
], dtype=np.float64)

SYNERGY_MATRIX = np.zeros((12, 8), dtype=np.float64)
SYNERGY_MATRIX[0:6, 0:4] = _LEG
# Right leg abduction mirrors: hip_roll sign flips for outward motion.
_right = _LEG.copy()
_right[0, 2] = -0.50
_right[5, 2] = 0.40
SYNERGY_MATRIX[6:12, 4:8] = _right

# group index per joint (0..7), per leg [hip_pitch, hip_roll+yaw, knee, ankle]
JOINT_GROUP = np.array([1, 0, 1, 2, 3, 3, 5, 4, 5, 6, 7, 7])


def synergy_to_joint_corr(synergy: np.ndarray) -> np.ndarray:
    """(8,) synergy activations 0..1 -> (12,) joint position corrections."""
    return (SYNERGY_MATRIX @ (np.asarray(synergy, dtype=np.float64) - 0.5)).astype(np.float32)


def group_gains(values8: np.ndarray) -> np.ndarray:
    """(8,) stiffness or damping group values -> (12,) per-joint values."""
    return np.asarray(values8, dtype=np.float64)[JOINT_GROUP].astype(np.float32)


def pd_gains(action: np.ndarray, kp_base=120.0, kp_scale=180.0,
             kd_base=6.0, kd_scale=10.0):
    """27-dim action -> per-joint (kp, kd) arrays (12,)."""
    kp = kp_base + kp_scale * group_gains(action[8:16])
    kd = kd_base + kd_scale * group_gains(action[16:24])
    return kp, kd
