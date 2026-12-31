"""Unitree G1 backend (MuJoCo Menagerie g1.xml, 29 DOF), legs-only control.

Chosen body, 2026-12-13: the ladder re-runs from Stage 1 on the G1.
The cerebellar model keeps the 89-in / 66-out contract by controlling
the 12 leg DOF; waist (3) and arms (14) are held at the home pose by
the spinal layer, and their mass is part of the body the model learns.

Model provenance: third_party/mujoco_menagerie/unitree_g1/scene.xml
(google-deepmind/mujoco_menagerie, BSD-3-Clause asset). The MJCF
declares position actuators (kp=500) with per-joint force ranges;
here they are converted to torque actuators (gain 1, bias 0,
ctrlrange = forcerange) so the same spinal PD + synergy mapping as
the example biped drives the legs. Note the MJCF knee force range
(139 N·m) exceeds Unitree's stated 90/120 N·m — flagged in the
Stage 1 profile; do not treat MJCF limits as hardware limits.

Obs/action semantics identical to sim/mujoco_sim.py after the
2026-12-13 decisions: fixed anatomical synergy matrix, per-joint-group
PD gains, body-frame lin_vel/accel, ang_vel native body-frame,
foot-frame CoP, yaw zeroed. Leg joint order in obs is
[hip_roll, hip_pitch, hip_yaw, knee, ankle_pitch, ankle_roll] per leg
(G1 MJCF order differs; mapped here).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sim.com_features import com_features
from sim.spinal_mapping import pd_gains, synergy_to_joint_corr

DEFAULT_MJCF = (Path(__file__).resolve().parent.parent
                / "third_party" / "mujoco_menagerie" / "unitree_g1" / "scene.xml")

DT = 0.002
TARGET_HEIGHT = 0.79  # pelvis height in the MJCF 'stand' keyframe

# Obs leg order -> G1 joint names, per leg.
_LEG_JOINTS = ["hip_roll", "hip_pitch", "hip_yaw", "knee",
               "ankle_pitch", "ankle_roll"]

# Spinal CPG baseline, same anatomical pattern as the example biped
# (hip_pitch axis +y: positive swings leg backward; knee positive =
# flexion). Untuned open-loop baseline, not a balance controller.
CPG_HIP_AMP = 0.20
CPG_KNEE_AMP = 0.70
CPG_ANKLE_COMP = 0.7
CPG_ROLL_AMP = 0.05
CPG_YAW_AMP = 0.02


def _quat_to_rpy(w, x, y, z):
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


class G1Sim:
    """G1 legs-only, 2 ms control ticks, Simulator protocol."""

    def __init__(self, mjcf_path=None, seed=0, max_steps=500, substeps=2,
                 target_vx=0.5, obs_version=1):
        # obs_version 1 = legacy 89-dim; 2 = 96-dim with CoM features
        # appended at obs[89:96] (com_v1, sim/com_features.py).
        assert obs_version in (1, 2)
        self.obs_version = obs_version
        self.support_weights = (1.0, 1.0)  # missing-foot simulations set 0
        # Cortex posture target (com_v1): desired CoM rel support centre
        # + support mode (0 double, +1 left, -1 right). Default = spinal
        # home. Appended at obs[96:99] in obs_version=2.
        self.target_com = (0.033, 0.0)
        self.support_mode = 0.0
        self.target_height = TARGET_HEIGHT
        import mujoco

        self._mj = mujoco
        path = Path(mjcf_path) if mjcf_path is not None else DEFAULT_MJCF
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.model.opt.timestep = 0.001
        # Convert position actuators to torque actuators.
        self.model.actuator_gainprm[:, 0] = 1.0
        self.model.actuator_biasprm[:, :] = 0.0
        self.model.actuator_ctrlrange[:] = self.model.actuator_forcerange[:]
        self.model.actuator_ctrllimited[:] = True
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.substeps = substeps
        self.target_vx = float(target_vx)
        self.step_count = 0
        self.phase = 0.0
        self.prev_action = np.zeros(27, dtype=np.float32)
        self.prev_lin_vel = np.zeros(3, dtype=np.float32)
        self._pelvis_id = self.model.body("pelvis").id
        # Leg joint/actuator indices in obs order.
        self._leg_qadr, self._leg_dof, self._leg_act = [], [], []
        for side in ("left", "right"):
            for jname in _LEG_JOINTS:
                name = f"{side}_{jname}_joint"
                jid = self.model.joint(name).id
                self._leg_qadr.append(int(self.model.jnt_qposadr[jid]))
                self._leg_dof.append(int(self.model.jnt_dofadr[jid]))
                self._leg_act.append(self.model.actuator(name).id)
        self._leg_qadr = np.array(self._leg_qadr)
        self._leg_dof = np.array(self._leg_dof)
        self._leg_act = np.array(self._leg_act)
        self._leg_torque_limit = np.abs(
            self.model.actuator_forcerange[self._leg_act, 1]).astype(np.float32)
        # Waist/arm joints held at home pose by the spinal layer.
        leg_set = set(self._leg_act.tolist())
        self._hold_act = np.array([a for a in range(self.model.nu)
                                   if a not in leg_set])
        self._hold_qadr = np.array(
            [int(self.model.jnt_qposadr[int(self.model.actuator_trnid[a, 0])])
             for a in self._hold_act])
        self._hold_dof = np.array(
            [int(self.model.jnt_dofadr[int(self.model.actuator_trnid[a, 0])])
             for a in self._hold_act])
        self._home_qpos = self.model.key_qpos[0].copy()
        self._home_ctrl = self.model.key_ctrl[0].copy()
        # Foot contact geoms: collision spheres on ankle_roll links.
        self._foot_geoms = {"L": set(), "R": set()}
        for g in range(self.model.ngeom):
            body = self.model.body(self.model.geom_bodyid[g]).name
            if self.model.geom_contype[g] == 0:
                continue
            if body == "left_ankle_roll_link":
                self._foot_geoms["L"].add(g)
            elif body == "right_ankle_roll_link":
                self._foot_geoms["R"].add(g)
        self._foot_body = {"L": self.model.body("left_ankle_roll_link").id,
                           "R": self.model.body("right_ankle_roll_link").id}

    # -- protocol ---------------------------------------------------------
    def reset(self, target_vx=None):
        if target_vx is not None:
            self.target_vx = float(target_vx)
        self.step_count = 0
        self.phase = 0.0
        self.prev_action = np.zeros(27, dtype=np.float32)
        self.data.qpos[:] = self._home_qpos
        self.data.qpos[self._leg_qadr] += 0.03 * self.rng.standard_normal(12)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self._mj.mj_forward(self.model, self.data)
        hold = np.zeros(27, dtype=np.float32)
        hold[0:8] = 0.5
        hold[8:16] = 1.2
        hold[16:24] = 1.0
        for _ in range(5):
            self._apply_action(hold, advance_phase=False, cpg_scale=0.0)
        self.prev_lin_vel = self.data.qvel[0:3].astype(np.float32).copy()
        return self._obs(self.prev_action)

    def _apply_action(self, action, advance_phase=True, cpg_scale=1.0, extra_q_offset=None):
        if advance_phase:
            self.phase += 2 * np.pi * 1.2 * DT + float(action[24])
        joint_corr = synergy_to_joint_corr(action[0:8])
        cpg = np.zeros(12, dtype=np.float32)
        for leg, offset in enumerate((0.0, np.pi)):
            ph = self.phase + offset
            b = leg * 6
            hip = -CPG_HIP_AMP * np.sin(ph)
            knee = CPG_KNEE_AMP * max(0.0, np.sin(ph))
            cpg[b + 0] = CPG_ROLL_AMP * np.sin(ph)    # hip_roll
            cpg[b + 1] = hip                          # hip_pitch
            cpg[b + 2] = CPG_YAW_AMP * np.sin(ph)     # hip_yaw
            cpg[b + 3] = knee                         # knee
            cpg[b + 4] = -CPG_ANKLE_COMP * (hip + knee)  # ankle_pitch
            cpg[b + 5] = CPG_ROLL_AMP * np.sin(ph)    # ankle_roll
        q_target = cpg_scale * cpg + joint_corr
        if extra_q_offset is not None:
            q_target = q_target + np.asarray(extra_q_offset, dtype=np.float32)
        q_target[1] += float(action[25]) * 0.5
        q_target[7] += float(action[25]) * 0.5
        q_target[0] += float(action[26]) * 0.5
        q_target[6] += float(action[26]) * 0.5
        kp, kd = pd_gains(action)
        q = self.data.qpos[self._leg_qadr].astype(np.float32)
        qdot = self.data.qvel[self._leg_dof].astype(np.float32)
        torque = np.clip(kp * (q_target - q) - kd * qdot,
                         -self._leg_torque_limit, self._leg_torque_limit)
        # Waist/arms: spinal PD hold at home pose.
        hold_q = self.data.qpos[self._hold_qadr]
        hold_qdot = self.data.qvel[self._hold_dof]
        hold_target = self._home_qpos[self._hold_qadr]
        hold_torque = np.clip(200.0 * (hold_target - hold_q) - 10.0 * hold_qdot,
                              self.model.actuator_forcerange[self._hold_act, 0],
                              self.model.actuator_forcerange[self._hold_act, 1])
        for _ in range(self.substeps):
            self.data.ctrl[self._leg_act] = torque
            self.data.ctrl[self._hold_act] = hold_torque
            self._mj.mj_step(self.model, self.data)

    def step(self, action, extra_q_offset=None, cpg_scale=1.0):
        action = np.clip(np.asarray(action, dtype=np.float32),
                         [-0.0] * 8 + [0.5] * 16 + [-0.05, -0.1, -0.1],
                         [1.0] * 8 + [2.0] * 16 + [0.05, 0.1, 0.1])
        self.step_count += 1
        self._apply_action(action, cpg_scale=cpg_scale,
                           extra_q_offset=extra_q_offset)
        obs = self._obs(action)
        self.prev_action = action.copy()
        rpy = obs[36:39]
        pelvis_z = float(self.data.xpos[self._pelvis_id, 2])
        fallen = bool(abs(rpy[0]) > 0.6 or abs(rpy[1]) > 0.6 or pelvis_z < 0.45)
        tau = obs[24:36]
        reward = -abs(float(obs[39]) - self.target_vx) - 0.001 * float(np.sum(np.abs(tau)))
        if fallen:
            reward -= 10.0
        done = fallen or self.step_count >= self.max_steps
        return obs, reward, done, {"fallen": fallen, "torso_height": pelvis_z,
                                    "prediction_error": 0.0}

    # -- observation --------------------------------------------------------
    def _foot_contact(self):
        fz = {"L": 0.0, "R": 0.0}
        wpos = {"L": np.zeros(3), "R": np.zeros(3)}
        force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            side = None
            if c.geom1 in self._foot_geoms["L"] or c.geom2 in self._foot_geoms["L"]:
                side = "L"
            elif c.geom1 in self._foot_geoms["R"] or c.geom2 in self._foot_geoms["R"]:
                side = "R"
            if side is None:
                continue
            self._mj.mj_contactForce(self.model, self.data, i, force)
            f_n = max(float(force[0]), 0.0)
            fz[side] += f_n
            wpos[side] += f_n * np.asarray(c.pos, dtype=np.float64)
        out = np.zeros(8, dtype=np.float32)
        out[0], out[1] = fz["L"], fz["R"]
        out[2] = 1.0 if fz["L"] > 5.0 else 0.0
        out[3] = 1.0 if fz["R"] > 5.0 else 0.0
        for k, side in enumerate(("L", "R")):
            f = fz[side]
            if f > 1e-6:
                cop_world = wpos[side] / f
                foot_pos = self.data.xpos[self._foot_body[side]]
                r_foot = self.data.xmat[self._foot_body[side]].reshape(3, 3)
                cop_foot = r_foot.T @ (cop_world - foot_pos)
                out[4 + 2 * k] = np.clip(cop_foot[0], -0.12, 0.16)
                out[5 + 2 * k] = np.clip(cop_foot[1], -0.08, 0.08)
        return out

    def _obs(self, prev_action):
        q = self.data.qpos[self._leg_qadr].astype(np.float32)
        qdot = self.data.qvel[self._leg_dof].astype(np.float32)
        tau = np.asarray(self.data.actuator_force[self._leg_act],
                         dtype=np.float32).copy()
        quat = self.data.xquat[self._pelvis_id]
        rpy = _quat_to_rpy(*[float(v) for v in quat])
        yaw = float(rpy[2])
        rpy[2] = 0.0  # yaw zeroed
        lin_vel_world = self.data.qvel[0:3].astype(np.float64).copy()
        ang_vel = self.data.qvel[3:6].astype(np.float32).copy()
        r_pelvis = self.data.xmat[self._pelvis_id].reshape(3, 3)
        lin_vel = (r_pelvis.T @ lin_vel_world).astype(np.float32)
        accel_world = (lin_vel_world - self.prev_lin_vel) / DT
        accel_world = accel_world + np.array([0.0, 0.0, 9.81])
        accel = (r_pelvis.T @ accel_world).astype(np.float32)
        self.prev_lin_vel = lin_vel_world.astype(np.float32)
        foot = self._foot_contact()
        target = np.array([self.target_vx, 0.0, 0.0, self.target_height,
                           np.sin(self.phase), np.cos(self.phase)],
                          dtype=np.float32)
        obs = np.concatenate([q, qdot, tau, rpy, lin_vel, ang_vel, accel,
                              foot, target, prev_action]).astype(np.float32)
        if self.obs_version == 2:
            com = com_features(self._mj, self.model, self.data,
                               self._pelvis_id,
                               (self._foot_body["L"], self._foot_body["R"]),
                               yaw, support_weights=self.support_weights)
            tgt = np.array([self.target_com[0], self.target_com[1],
                            self.support_mode], dtype=np.float32)
            obs = np.concatenate([obs, com, tgt]).astype(np.float32)
        return obs


def load_g1_sim(**kwargs) -> G1Sim:
    return G1Sim(**kwargs)
