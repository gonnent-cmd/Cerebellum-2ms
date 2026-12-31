"""Audit the reference frames mixed into the 89-dim observation.

Follow-up to data/mujoco_babbling_v2_forward_baseline.md, which left two
caveats open: base_accel (45:48) is world-frame, and the frame of
base_ang_vel (42:45, MuJoCo freejoint qvel) was unverified. This script
settles the ang_vel question two independent ways and inventories every
obs / next_state field by frame, so a "body-frame" conversion (v2b) can
be scoped correctly instead of rotating lin_vel alone.

Findings (2026-12-12, see data/obs_frame_audit.md):
  * lin_vel  (39:42) world frame   -- freejoint qvel[0:3]
  * ang_vel  (42:45) BODY frame    -- freejoint qvel[3:6]; do NOT rotate
  * accel    (45:48) world frame   -- finite diff of world lin_vel + g
  * CoP      (52:56) world-xy offset from foot origin, clipped +-0.12
  * rpy yaw  (38)    absolute world heading
  * q/qdot/tau, Fz, contact, target, efference copy: frame-free / body

Run: .venv-mujoco/bin/python scripts/audit_obs_frames.py
(numpy-only parts also run under plain python3; the MuJoCo freejoint
experiment is skipped if mujoco is not importable.)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DT = 0.002


def rpy_to_R(rpy: np.ndarray) -> np.ndarray:
    """(N,3) roll/pitch/yaw -> (N,3,3), R = Rz(yaw) Ry(pitch) Rx(roll).

    Matches sim.mujoco_sim._quat_to_rpy's convention.
    """
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty((len(rpy), 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


def rotvec_small(R: np.ndarray) -> np.ndarray:
    """Rotation vector for small-angle (N,3,3) matrices (one 2 ms tick)."""
    return np.stack([R[:, 2, 1] - R[:, 1, 2],
                     R[:, 0, 2] - R[:, 2, 0],
                     R[:, 1, 0] - R[:, 0, 1]], axis=1) / 2.0


def mujoco_freejoint_experiment() -> None:
    """Yaw the torso +90 deg (body x -> world +y), inject unit qvel,
    step 1 ms with gravity off, and see which way it actually moves."""
    try:
        import mujoco
    except ImportError:
        print("[skip] mujoco not importable; freejoint experiment skipped")
        return
    model = mujoco.MjModel.from_xml_path(str(ROOT / "sim" / "biped12.xml"))
    model.opt.gravity[:] = 0.0
    model.opt.timestep = 0.001
    print("MuJoCo freejoint experiment (torso yaw +90 deg, body x = world +y):")
    for label, qvel in [("qvel lin=(1,0,0)", [1, 0, 0, 0, 0, 0]),
                        ("qvel ang=(1,0,0)", [0, 0, 0, 1, 0, 0])]:
        data = mujoco.MjData(model)
        data.qpos[:] = 0.0
        data.qpos[0:3] = [0, 0, 5]
        data.qpos[3:7] = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
        data.qvel[:] = 0.0
        data.qvel[0:6] = qvel
        mujoco.mj_forward(model, data)
        p0 = data.qpos[0:3].copy()
        mujoco.mj_step(model, data)
        w, x, y, z = data.qpos[3:7]
        rpy = np.array([[math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                         math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
                         math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))]])
        R0 = rpy_to_R(np.array([[0.0, 0.0, math.pi / 2]]))[0]
        R1 = rpy_to_R(rpy)[0]
        body_incr = rotvec_small((R0.T @ R1)[None])[0] * 1000
        world_incr = rotvec_small((R1 @ R0.T)[None])[0] * 1000
        print(f"  {label}: dpos(mm)={np.round((data.qpos[0:3] - p0) * 1000, 3)} "
              f"rot body-incr(mrad)={np.round(body_incr, 3)} "
              f"world-incr(mrad)={np.round(world_incr, 3)}")
    print("  -> lin qvel moves along WORLD x (world frame);")
    print("     ang qvel rotates about BODY x (body frame). Asymmetric.")


def v2_frame_audit() -> None:
    z = np.load(ROOT / "data" / "mujoco_babbling_v2.npz")
    obs = z["obs"].astype(np.float64)
    nxt = z["next_state"].astype(np.float64)
    print(f"\nv2 obs {obs.shape}, next_state {nxt.shape}")

    R = rpy_to_R(obs[:, 36:39])
    Rn = rpy_to_R(nxt[:, 24:27])
    Rt = np.transpose(R, (0, 2, 1))

    # --- ang_vel frame from the data itself: rotation increment / dt ---
    w_body = rotvec_small(np.einsum("nij,njk->nik", Rt, Rn)) / DT
    w_world = rotvec_small(np.einsum("nij,njk->nik", Rn, Rt)) / DT
    ang_mid = (obs[:, 42:45] + nxt[:, 27:30]) / 2.0
    for name, w in [("body increment", w_body), ("world increment", w_world)]:
        e = w - ang_mid
        print(f"  ang_vel vs {name:16s} RMSE={np.sqrt((e ** 2).mean()):.4f} rad/s "
              f"(per-axis {np.round(np.sqrt((e ** 2).mean(0)), 4)})")
    mask = np.abs(obs[:, 38]) > 0.3
    for name, w in [("body", w_body), ("world", w_world)]:
        e = (w - ang_mid)[mask]
        print(f"    |yaw|>0.3 ({mask.mean():.1%} of ticks): {name} RMSE="
              f"{np.sqrt((e ** 2).mean()):.4f} rad/s")
    print("  -> ang_vel is BODY frame; rotating it in a v2b would corrupt it.")

    # --- world-frame fields: size of the body-frame correction ---
    yaw = obs[:, 38]
    print(f"  yaw: mean={yaw.mean():.3f} std={yaw.std():.3f} "
          f"range=[{yaw.min():.3f}, {yaw.max():.3f}] rad (absolute heading)")
    for name, sl in [("lin_vel", (39, 42)), ("accel", (45, 48))]:
        v = obs[:, sl[0]:sl[1]]
        v_body = np.einsum("nij,nj->ni", Rt, v)
        print(f"  {name}: |body-world| mean per axis = "
              f"{np.round(np.abs(v_body - v).mean(0), 3)}")

    # --- CoP: world-xy offset, yaw-rotation is only an approximation ---
    cy, sy = np.cos(yaw), np.sin(yaw)
    for side, (fz_i, cop_sl) in enumerate([(48, (52, 54)), (49, (54, 56))]):
        c = obs[:, cop_sl[0]:cop_sl[1]]
        contact = obs[:, fz_i] > 5.0
        c_yaw = np.stack([cy * c[:, 0] + sy * c[:, 1],
                          -sy * c[:, 0] + cy * c[:, 1]], axis=1)
        d = np.linalg.norm((c_yaw - c)[contact], axis=1)
        clipped = (np.abs(c[contact]) >= 0.119).any(axis=1).mean()
        print(f"  CoP side {side}: contact {contact.mean():.1%}, "
              f"|yaw-rotated - world| mean={d.mean():.4f} m p90="
              f"{np.percentile(d, 90):.4f} m, clipped at +-0.12 on "
              f"{clipped:.1%} of contact ticks")


def cop_approx_error() -> None:
    """How good is yaw-rotating the stored world-xy CoP, vs the true
    foot-frame CoP? Live check: re-run babbling in MuJoCo and compare
    both against the contact geometry. The stored CoP has no z
    component and is clipped, so exact offline conversion is impossible;
    this bounds the yaw-only approximation."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("[skip] mujoco not importable; CoP approximation check skipped")
        return
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.collect_mujoco_data import babbling_action
    from sim.mujoco_sim import load_mujoco_sim

    records = []
    sim = load_mujoco_sim(seed=3, max_steps=1000)
    orig = sim._foot_contact

    def patched():
        out = orig()
        for k, side in enumerate(("L", "R")):
            if out[k] <= 5.0:
                continue
            wpos, ftot = np.zeros(3), 0.0
            for i in range(sim.data.ncon):
                c = sim.data.contact[i]
                if sim._foot_geom[side] not in (c.geom1, c.geom2):
                    continue
                force = np.zeros(6)
                sim._mj.mj_contactForce(sim.model, sim.data, i, force)
                fn = max(float(force[0]), 0.0)
                wpos += fn * np.asarray(c.pos)
                ftot += fn
            if ftot <= 1e-6:
                continue
            foot_pos = sim.data.xpos[sim._foot_body[side]]
            xmat = sim.data.xmat[sim._foot_body[side]].reshape(3, 3)
            true_foot = (xmat.T @ (wpos / ftot - foot_pos))[:2]
            records.append((out[4 + 2 * k:6 + 2 * k].copy(), true_foot,
                            sim.data.qpos[3:7].copy()))
        return out

    sim._foot_contact = patched
    rng = np.random.default_rng(4)
    for _ep in range(10):
        sim.reset()
        prev = np.array([0.5] * 8 + [1.2] * 8 + [1.0] * 8 + [0, 0, 0],
                        dtype=np.float32)
        for t in range(1000):
            act = babbling_action(rng, prev, t)
            prev = act
            _obs, _r, done, _info = sim.step(act)
            if done:
                break
    err_yaw, err_world = [], []
    for world_xy, true_foot, quat in records:
        w, x, y, z = quat
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cy, sy = math.cos(yaw), math.sin(yaw)
        approx = np.array([cy * world_xy[0] + sy * world_xy[1],
                           -sy * world_xy[0] + cy * world_xy[1]])
        err_yaw.append(np.linalg.norm(approx - true_foot))
        err_world.append(np.linalg.norm(world_xy - true_foot))
    print(f"\nCoP live check ({len(records)} contact samples, 10 babbling "
          f"episodes):")
    print(f"  world-xy as stored vs true foot-frame: mean err "
          f"{np.mean(err_world):.4f} m, p90 {np.percentile(err_world, 90):.4f} m")
    print(f"  yaw-rotated approx vs true foot-frame: mean err "
          f"{np.mean(err_yaw):.4f} m, p90 {np.percentile(err_yaw, 90):.4f} m")


if __name__ == "__main__":
    mujoco_freejoint_experiment()
    v2_frame_audit()
    cop_approx_error()
