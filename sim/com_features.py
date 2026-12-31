"""Centre-of-mass features for obs_version=2 (com_v1, 2026-12-29).

7 dims appended at obs[89:96]:
  com_rel_xy (2)  CoM xy relative to support centre, yaw-aligned (m)
  com_height (1)  CoM z above ground plane (m)
  com_vel_xy (2)  analytic CoM velocity xy, yaw-aligned (m/s)
  capture_offset_xy (2)  com_rel + com_vel/omega, yaw-aligned (m)

Support centre = midpoint of the two foot-body origins projected to
xy: defined in double/single support and airborne, no contact
weighting so no jumps on contact toggle. Yaw-aligned frame = world
xy rotated by -pelvis/torso yaw (heading-invariant, like yaw-zeroed
rpy). omega uses the spinal layer's COM_HEIGHT so the capture point
here is the same quantity sim/spinal_balance.py acts on (there in
world frame; here relative to support centre, yaw-aligned).
"""
from __future__ import annotations

import numpy as np

COM_HEIGHT_REF = 0.692  # sim/spinal_balance.py COM_HEIGHT
OMEGA = float(np.sqrt(9.81 / COM_HEIGHT_REF))


def com_features(mj, model, data, root_body_id, foot_body_ids, yaw,
                 support_weights=(1.0, 1.0)):
    """Return (7,) float32 CoM features for the current MuJoCo state.

    root_body_id: body whose subtree is the whole robot (pelvis/torso).
    foot_body_ids: (left_id, right_id). yaw: pelvis/torso heading (rad).
    """
    mj.mj_subtreeVel(model, data)
    com = np.asarray(data.subtree_com[root_body_id], dtype=np.float64)
    vel = np.asarray(data.subtree_linvel[root_body_id], dtype=np.float64)
    foot_l = np.asarray(data.xpos[foot_body_ids[0]], dtype=np.float64)
    foot_r = np.asarray(data.xpos[foot_body_ids[1]], dtype=np.float64)
    wl, wr = support_weights
    # Missing-foot case: weight 0 for the absent foot, centre = the
    # remaining foot origin (jump at the event is a real signal).
    support_centre = (wl * foot_l[:2] + wr * foot_r[:2]) / (wl + wr)
    c, s = np.cos(yaw), np.sin(yaw)
    # world -> yaw-aligned: rotate by -yaw
    def rot(v):
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
    com_rel = rot(com[:2] - support_centre)
    com_vel = rot(vel[:2])
    capture = com_rel + com_vel / OMEGA
    return np.array([com_rel[0], com_rel[1], com[2],
                     com_vel[0], com_vel[1],
                     capture[0], capture[1]], dtype=np.float32)
