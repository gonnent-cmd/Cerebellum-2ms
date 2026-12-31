"""MuJoCo backend for the 12-DOF example biped — REAL physics.

Implements the Simulator protocol (sim/interface.py) on top of
mujoco.MjModel / MjData for sim/biped12.xml, so the training pipeline
can collect babbling / behaviour-cloning data from a real physics
engine instead of the sinusoidal mock in mock_sim.py.

Mapping (both directions), per the scaffold's I/O contract:
  * model action (27) -> MuJoCo torques: synergy (8) is projected to
    12 joint-position targets through the fixed full-rank anatomical
    spinal matrix (sim/spinal_mapping.py, option a approved
    2026-12-13; the old sine mixing was rank 2); a CPG sinusoid
    (antiphase between legs) is added as the spinal baseline pattern;
    stiffness/damping (16) set per-joint-group PD gains; CPG phase
    (1) advances the gait phase; foot placement (2) biases hip
    pitch/roll targets. Torques are PD + clamp (+-150 Nm).
  * MuJoCo state -> obs (89), layout in model.INPUT_SLICES, with the
    body-frame package approved 2026-12-13: q/qdot/tau from the 12
    hinges and motors, roll/pitch from the torso quaternion with yaw
    ZEROED, base lin_vel rotated to BODY frame, ang_vel body-frame
    natively (never rotated), accel rotated to body-frame specific
    force (z ~ +9.81 at rest), foot Fz and FOOT-frame CoP from
    contact normal forces, target from the main-brain target
    (vx 0.5 m/s body-forward, height 0.75 m), efference copy =
    previous action.
  * Reward / done: same convention as sim/mock_sim.py (velocity
    tracking minus energy minus a 10-point fall penalty; fall when
    |roll| or |pitch| > 0.6 rad or torso height < 0.5 m).

Control tick is 2 ms; the model timestep is 1 ms (2 substeps/tick).
The CPG amplitudes and PD gains are a first-pass spinal baseline,
NOT a tuned gait: expect the biped to fall after a few seconds of
open-loop walking. That is realistic — falls are data, and the
training plan's Stage 1 (motor babbling) only needs short episodes.
Do not read standing time as a claim about the design's balance.

Install: .venv-mujoco/bin/pip install mujoco (or pip install mujoco
in the project venv), then load_mujoco_sim().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_MJCF = Path(__file__).resolve().parent / "biped12.xml"

# Joint order in biped12.xml (and therefore in obs q/qdot/tau):
# left leg then right leg; per leg: hip_roll, hip_pitch, hip_yaw,
# knee_pitch, ankle_pitch, ankle_roll.
# Spinal CPG baseline, anatomical pitch pattern (fixed 2026-12-11 after
# the babbling-data audit found the gait walking backwards). The biped
# faces +x (foot toe offset +0.02 m in biped12.xml) and hip_pitch axis
# is +y, so a POSITIVE hip angle swings the leg backwards (-x). The old
# generic pattern (AMP * sin(phase + j*0.5) for every joint) therefore
# propelled the body at vx ~ -0.53 m/s against a +0.5 target; simply
# reversing the phase direction did not fix it (vx ~ -0.40). The
# pattern below was checked in MuJoCo over 10 seeds, neutral action:
# hip swings forward as -sin(phase), the knee flexes (positive =
# heel back) only during that leg's swing half-cycle, and the ankle
# compensates hip+knee to keep the foot roughly flat. Result:
# vx ~ +0.44 m/s, episodes ~811 ticks before a forward pitch fall,
# vs vx ~ -0.53 m/s and ~396 ticks for the old pattern. It is still
# an untuned open-loop baseline, not a balance controller.
CPG_HIP_AMP = 0.20
CPG_KNEE_AMP = 0.70
CPG_ANKLE_COMP = 0.7
CPG_ROLL_AMP = 0.05
CPG_YAW_AMP = 0.02
from sim.com_features import com_features
from sim.spinal_mapping import pd_gains, synergy_to_joint_corr

DT = 0.002
TARGET_VX = 0.5
TARGET_HEIGHT = 0.75


def _quat_to_rpy(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Quaternion (w, x, y, z) -> roll, pitch, yaw (rad)."""
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


class MuJoCoBipedSim:
    """12-DOF biped in MuJoCo, 2 ms control ticks, Simulator protocol."""

    def __init__(self, mjcf_path: str | Path | None = None, seed: int = 0,
                 max_steps: int = 500, substeps: int = 2,
                 obs_version: int = 1):
        assert obs_version in (1, 2)
        self.obs_version = obs_version
        import mujoco

        self._mj = mujoco
        path = Path(mjcf_path) if mjcf_path is not None else DEFAULT_MJCF
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.model.opt.timestep = 0.001
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.substeps = substeps
        self.step_count = 0
        self.phase = 0.0
        self.prev_action = np.zeros(27, dtype=np.float32)
        self.prev_lin_vel = np.zeros(3, dtype=np.float32)
        self._torso_id = self.model.body("torso").id
        self._foot_geom = {
            "L": self.model.geom("foot_L_geom").id,
            "R": self.model.geom("foot_R_geom").id,
        }
        self._foot_body = {
            "L": self.model.body("foot_L").id,
            "R": self.model.body("foot_R").id,
        }

    # -- protocol ---------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.phase = 0.0
        self.prev_action = np.zeros(27, dtype=np.float32)
        self.prev_lin_vel = np.zeros(3, dtype=np.float32)
        self.data.qpos[:] = 0.0
        self.data.qpos[0:3] = [0.0, 0.0, 1.0]      # torso position
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # torso quat (w, x, y, z)
        self.data.qpos[7:19] = 0.05 * self.rng.standard_normal(12)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self._mj.mj_forward(self.model, self.data)
        # Let the feet settle into contact under a neutral PD hold
        # (synergy 0.5, stiffness 1.2, damping 1.0); free-falling the
        # first ticks would spike the contact forces and the accel obs.
        hold = np.zeros(27, dtype=np.float32)
        hold[0:8] = 0.5
        hold[8:16] = 1.2
        hold[16:24] = 1.0
        for _ in range(5):
            self._apply_action(hold, advance_phase=False, cpg_scale=0.0)
        self.prev_lin_vel = self.data.qvel[0:3].astype(np.float32).copy()
        return self._obs(self.prev_action)

    def _apply_action(self, action: np.ndarray, advance_phase: bool = True,
                      cpg_scale: float = 1.0):
        """One 2 ms control tick: action -> PD torques -> MuJoCo substeps.

        cpg_scale=0 holds a straight-leg pose (used while the feet settle
        on reset); normal ticks run the spinal CPG baseline at scale 1.
        """
        if advance_phase:
            self.phase += 2 * np.pi * 1.2 * DT + float(action[24])

        # --- action -> joint targets (spinal baseline + synergy correction)
        synergy = action[0:8]
        joint_corr = synergy_to_joint_corr(synergy)
        cpg = np.zeros(12, dtype=np.float32)
        for leg, offset in enumerate((0.0, np.pi)):  # legs in antiphase
            ph = self.phase + offset
            b = leg * 6
            hip = -CPG_HIP_AMP * np.sin(ph)
            knee = CPG_KNEE_AMP * max(0.0, np.sin(ph))
            cpg[b + 0] = CPG_ROLL_AMP * np.sin(ph)    # hip_roll
            cpg[b + 1] = hip                          # hip_pitch
            cpg[b + 2] = CPG_YAW_AMP * np.sin(ph)     # hip_yaw
            cpg[b + 3] = knee                         # knee_pitch
            cpg[b + 4] = -CPG_ANKLE_COMP * (hip + knee)  # ankle_pitch
            cpg[b + 5] = CPG_ROLL_AMP * np.sin(ph)    # ankle_roll
        q_target = cpg_scale * cpg + joint_corr
        q_target[1] += float(action[25]) * 0.5   # foot place x -> hip pitch L
        q_target[7] += float(action[25]) * 0.5   # foot place x -> hip pitch R
        q_target[0] += float(action[26]) * 0.5   # foot place y -> hip roll L
        q_target[6] += float(action[26]) * 0.5   # foot place y -> hip roll R

        # --- PD torque (stiffness/damping set per-joint-group gains)
        kp, kd = pd_gains(action)
        q = self.data.qpos[7:19].astype(np.float32)
        qdot = self.data.qvel[6:18].astype(np.float32)
        torque = np.clip(kp * (q_target - q) - kd * qdot, -150.0, 150.0)
        for _ in range(self.substeps):
            self.data.ctrl[:] = torque
            self._mj.mj_step(self.model, self.data)

    def step(self, action: np.ndarray):
        assert np.asarray(action).shape == (27,), "action must be (27,)"
        action = np.clip(np.asarray(action, dtype=np.float32),
                         [-0.0] * 8 + [0.5] * 16 + [-0.05, -0.1, -0.1],
                         [1.0] * 8 + [2.0] * 16 + [0.05, 0.1, 0.1])
        self.step_count += 1
        self._apply_action(action)

        obs = self._obs(action)
        self.prev_action = action.copy()
        rpy = obs[36:39]
        torso_z = float(self.data.xpos[self._torso_id, 2])
        fallen = bool(abs(rpy[0]) > 0.6 or abs(rpy[1]) > 0.6 or torso_z < 0.5)
        tau = obs[24:36]
        reward = -abs(float(obs[39]) - TARGET_VX) - 0.001 * float(np.sum(np.abs(tau)))
        if fallen:
            reward -= 10.0
        done = fallen or self.step_count >= self.max_steps
        return obs, reward, done, {"fallen": fallen, "torso_height": torso_z,
                                    "prediction_error": 0.0}

    # -- observation --------------------------------------------------------
    def _foot_contact(self) -> np.ndarray:
        """Foot obs, layout in model.INPUT_SLICES foot slice (48:56):
        [Fz L, Fz R, contact L, contact R, CoP Lx, Ly, Rx, Ry]."""
        fz = {"L": 0.0, "R": 0.0}
        wpos = {"L": np.zeros(3), "R": np.zeros(3)}
        force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            side = None
            if c.geom1 == self._foot_geom["L"] or c.geom2 == self._foot_geom["L"]:
                side = "L"
            elif c.geom1 == self._foot_geom["R"] or c.geom2 == self._foot_geom["R"]:
                side = "R"
            if side is None:
                continue
            self._mj.mj_contactForce(self.model, self.data, i, force)
            f_n = max(float(force[0]), 0.0)  # contact-frame normal force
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
                # Foot-frame CoP (2026-12-13 package): rotate the world
                # offset into the foot body frame; clip wider than the
                # +0.14 m toe extent so toe loading is not destroyed.
                r_foot = self.data.xmat[self._foot_body[side]].reshape(3, 3)
                cop_foot = r_foot.T @ (cop_world - foot_pos)
                out[4 + 2 * k] = np.clip(cop_foot[0], -0.12, 0.16)
                out[5 + 2 * k] = np.clip(cop_foot[1], -0.08, 0.08)
        return out

    def _obs(self, prev_action: np.ndarray) -> np.ndarray:
        q = self.data.qpos[7:19].astype(np.float32)
        qdot = self.data.qvel[6:18].astype(np.float32)
        tau = np.asarray(self.data.actuator_force, dtype=np.float32).copy()
        quat = self.data.xquat[self._torso_id]  # (w, x, y, z)
        rpy = _quat_to_rpy(*[float(v) for v in quat])
        yaw = float(rpy[2])
        rpy[2] = 0.0  # yaw zeroed: heading-invariant obs (2026-12-13)
        # freejoint qvel asymmetry: lin_vel world-frame, ang_vel body.
        lin_vel_world = self.data.qvel[0:3].astype(np.float64).copy()
        ang_vel = self.data.qvel[3:6].astype(np.float32).copy()
        r_torso = self.data.xmat[self._torso_id].reshape(3, 3)
        lin_vel = (r_torso.T @ lin_vel_world).astype(np.float32)
        accel_world = (lin_vel_world - self.prev_lin_vel) / DT
        accel_world = accel_world + np.array([0.0, 0.0, 9.81])
        accel = (r_torso.T @ accel_world).astype(np.float32)
        self.prev_lin_vel = lin_vel_world.astype(np.float32)
        foot = self._foot_contact()
        target = np.array([TARGET_VX, 0.0, 0.0, TARGET_HEIGHT,
                           np.sin(self.phase), np.cos(self.phase)],
                          dtype=np.float32)
        obs = np.concatenate([q, qdot, tau, rpy, lin_vel, ang_vel, accel,
                              foot, target, prev_action]).astype(np.float32)
        if self.obs_version == 2:
            com = com_features(self._mj, self.model, self.data,
                               self._torso_id,
                               (self._foot_body["L"], self._foot_body["R"]),
                               yaw)
            obs = np.concatenate([obs, com]).astype(np.float32)
        return obs


def load_mujoco_sim(mjcf_path: str | Path | None = None, **kwargs) -> MuJoCoBipedSim:
    """Build the MuJoCo backend (default: the 12-DOF example biped)."""
    return MuJoCoBipedSim(mjcf_path=mjcf_path, **kwargs)
