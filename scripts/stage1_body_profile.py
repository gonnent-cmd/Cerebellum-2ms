"""Stage 1 of the user's training ladder: know the body before commanding it.

1. Inventory every connected body part from the MJCF (the body's own
   declared limits): joints, axes, angle ranges, actuator torque limits,
   damping/armature, link masses and geometry, sensors.
2. Where declared limits are missing or need checking, actively probe:
   drive each joint slowly toward and past its limit in a suspended
   harness (torso pinned, feet off the ground) and record the feedback
   the body gives back -- angle actually reached, blocking onset
   (tracking error growth), torque at blocking, peak speed, direction.
3. Gravity holding-torque profile per joint (inverse-dynamics bias
   force across the range) and self-collision check at range extremes.

Output: data/stage1_body_profile.json (machine-readable, feeds later
stages) and data/stage1_body_profile.md (human summary).

Run: .venv-mujoco/bin/python scripts/stage1_body_profile.py [mjcf]
Default body is the 12-DOF example biped; pass a real robot MJCF
(e.g. Unitree G1) to profile that body instead -- the pipeline is the
same, the numbers are per-body.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MJCF = ROOT / "sim" / "biped12.xml"


def inventory(model: mujoco.MjModel) -> dict:
    bodies = []
    for i in range(model.nbody):
        name = model.body(i).name
        if name == "world":
            continue
        geoms = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == i and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                geoms.append({
                    "name": model.geom(g).name,
                    "type": mujoco.mjtGeom(model.geom_type[g]).name,
                    "size": [round(float(v), 4) for v in model.geom_size[g]],
                    "pos": [round(float(v), 4) for v in model.geom_pos[g]],
                })
        bodies.append({
            "name": name,
            "mass_kg": round(float(model.body_mass[i]), 3),
            "pos_in_parent": [round(float(v), 4) for v in model.body_pos[i]],
            "geoms": geoms,
        })

    joints = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        dof = int(model.jnt_dofadr[j])
        joints.append({
            "name": model.joint(j).name,
            "type": mujoco.mjtJoint(model.jnt_type[j]).name,
            "axis": [round(float(v), 3) for v in model.jnt_axis[j]],
            "range_rad": [round(float(v), 4) for v in model.jnt_range[j]],
            "range_deg": [round(float(np.degrees(v)), 1) for v in model.jnt_range[j]],
            "limited": bool(model.jnt_limited[j]),
            "damping": round(float(model.dof_damping[dof]), 4),
            "armature": round(float(model.dof_armature[dof]), 4),
            "qpos_adr": int(model.jnt_qposadr[j]),
            "dof_adr": dof,
        })

    actuators = []
    for a in range(model.nu):
        actuators.append({
            "name": model.actuator(a).name,
            "joint": model.joint(int(model.actuator_trnid[a, 0])).name,
            "ctrl_range": [float(v) for v in model.actuator_ctrlrange[a]],
            "force_range": [float(v) for v in model.actuator_forcerange[a]],
            "ctrl_limited": bool(model.actuator_ctrllimited[a]),
            "force_limited": bool(model.actuator_forcelimited[a]),
        })

    sensors = [model.sensor(s).name for s in range(model.nsensor)]
    return {
        "bodies": bodies,
        "joints": joints,
        "actuators": actuators,
        "sensors": sensors,
        "total_mass_kg": round(float(model.body_mass.sum()), 3),
        "n_dof": int(model.nv),
        "timestep_s": float(model.opt.timestep),
        "gravity": [float(v) for v in model.opt.gravity],
    }


def home_qpos(model):
    if model.nkey > 0:
        return model.key_qpos[0].copy()
    q = np.zeros(model.nq)
    q[2] = 1.0
    q[3] = 1.0
    return q


def nominal_pose(model, data, raise_z=0.0):
    data.qpos[:] = home_qpos(model)
    data.qpos[2] += raise_z
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)


def gravity_torque_profile(model, data, joint, n=25):
    """Holding torque vs angle: qfrc_bias (gravity+Coriolis) at rest."""
    lo, hi = joint["range_rad"]
    angles = np.linspace(lo, hi, n)
    torques = []
    for ang in angles:
        nominal_pose(model, data)
        data.qpos[joint["qpos_adr"]] = ang
        mujoco.mj_forward(model, data)
        torques.append(float(data.qfrc_bias[joint["dof_adr"]]))
    torques = np.array(torques)
    return {
        "angles_rad": [round(float(v), 4) for v in angles],
        "gravity_torque_nm": [round(float(v), 2) for v in torques],
        "peak_abs_nm": round(float(np.abs(torques).max()), 2),
        "peak_at_rad": round(float(angles[np.abs(torques).argmax()]), 4),
    }


def self_collision_at_extremes(model, data, joint):
    """Contacts (excluding floor) with this joint at each range end."""
    out = {}
    for label, ang in (("min", joint["range_rad"][0]), ("max", joint["range_rad"][1])):
        nominal_pose(model, data, raise_z=0.4)  # feet off the floor
        data.qpos[joint["qpos_adr"]] = ang
        mujoco.mj_forward(model, data)
        pairs = []
        for i in range(data.ncon):
            c = data.contact[i]
            n1 = model.geom(c.geom1).name or model.body(model.geom_bodyid[c.geom1]).name
            n2 = model.geom(c.geom2).name or model.body(model.geom_bodyid[c.geom2]).name
            if "floor" in (n1, n2):
                continue
            pairs.append(f"{n1}~{n2}")
        out[label] = sorted(set(pairs))
    return out


def probe_joint_limit(model, data, joint, direction, speed=0.5, overshoot=0.35,
                      kp=300.0, kd=20.0, torque_clamp=150.0):
    """Drive one joint past its declared limit in a suspended harness.

    Torso is pinned each substep (harness/suspension equivalent), other
    joints PD-hold neutral. Records the body's feedback: angle reached,
    blocking onset, torque and speed. This is the fallback for bodies
    that do not declare their own limits, and a check on those that do.
    """
    lo, hi = joint["range_rad"]
    home_ang = float(home_qpos(model)[joint["qpos_adr"]])
    limit = (hi if direction > 0 else lo) - home_ang  # offset from home
    target_end = limit + direction * overshoot
    nominal_pose(model, data, raise_z=0.4)
    home = home_qpos(model)
    pin_qpos = data.qpos[0:7].copy()
    dt = model.opt.timestep
    q_adr, dof = joint["qpos_adr"], joint["dof_adr"]
    # actuator index for each hinge dof (assumes one motor per joint)
    act_of_dof = {}
    for a in range(model.nu):
        jid = int(model.actuator_trnid[a, 0])
        act_of_dof[int(model.jnt_dofadr[jid])] = a

    t = 0.0
    target = 0.0
    reached = 0.0
    peak_torque = 0.0
    peak_speed = 0.0
    blocking_angle = None
    blocking_torque = None
    max_time = (abs(target_end) / speed) + 2.0
    while t < max_time:
        # ramp target toward and past the limit, then hold
        step = direction * speed * dt
        if direction > 0:
            target = min(target + step, target_end)
        else:
            target = max(target + step, target_end)
        # PD on all hinge joints: probed joint follows ramp from its
        # home angle, the rest hold home. Torque clamp per actuator
        # (forcerange if declared, else the probe cap).
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            qa, da = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
            tgt = home[qa] + target if qa == q_adr else home[qa]
            tau = kp * (tgt - data.qpos[qa]) - kd * data.qvel[da]
            act = act_of_dof.get(da)
            if act is None:
                continue
            lo_f, hi_f = model.actuator_forcerange[act]
            clamp = min(torque_clamp, hi_f) if hi_f > 0 else torque_clamp
            data.ctrl[act] = float(np.clip(tau, -clamp, clamp))
        mujoco.mj_step(model, data)
        # harness: pin the freejoint root
        data.qpos[0:7] = pin_qpos
        data.qvel[0:6] = 0.0
        t += dt
        ang = float(data.qpos[q_adr]) - float(home[q_adr])  # offset from home
        if direction > 0:
            reached = max(reached, ang)
        else:
            reached = min(reached, ang)
        tau_now = abs(float(data.ctrl[act_of_dof[dof]]))
        peak_torque = max(peak_torque, tau_now)
        peak_speed = max(peak_speed, abs(float(data.qvel[dof])))
        # blocking: target keeps moving but the joint stops following
        if blocking_angle is None and abs(target - ang) > 0.05 and abs(target) > 0.05:
            blocking_angle = round(ang + home_ang, 4)
            blocking_torque = round(tau_now, 2)
    return {
        "direction": "positive" if direction > 0 else "negative",
        "declared_limit_rad": round(float(limit + home_ang), 4),
        "home_angle_rad": round(home_ang, 4),
        "target_beyond_limit_rad": round(float(target_end), 4),
        "angle_reached_rad": round(float(reached + home_ang), 4),
        "blocking_onset_rad": blocking_angle,
        "torque_at_blocking_nm": blocking_torque,
        "peak_torque_nm": round(peak_torque, 2),
        "peak_speed_rad_s": round(peak_speed, 3),
        "probe_speed_rad_s": speed,
    }


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_prefix = "stage1_body_profile"
    for a in sys.argv[1:]:
        if a.startswith("--out-prefix="):
            out_prefix = a.split("=", 1)[1]
    mjcf = Path(args[0]) if args else DEFAULT_MJCF
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)

    inv = inventory(model)

    # nominal standing geometry: CoM and support polygon
    nominal_pose(model, data)
    root_id = 1  # first non-world body (torso / pelvis)
    com = data.subtree_com[root_id].copy()
    # Support polygon from foot collision geometry at home pose:
    # example biped foot boxes, G1 ankle_roll collision spheres.
    foot_boxes = []
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        body_name = model.body(model.geom_bodyid[g]).name
        is_foot = ("foot" in model.geom(g).name
                   or "ankle_roll" in body_name)
        if not is_foot:
            continue
        c = data.geom_xpos[g]
        s = model.geom_size[g]
        r = float(s[0]) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else 0.0
        sx = r if r else float(s[0])
        sy = r if r else float(s[1])
        foot_boxes.append((c[0] - sx, c[0] + sx, c[1] - sy, c[1] + sy))
    support = None
    margin = None
    if foot_boxes:
        support = {
            "x_min": round(float(min(b[0] for b in foot_boxes)), 4),
            "x_max": round(float(max(b[1] for b in foot_boxes)), 4),
            "y_min": round(float(min(b[2] for b in foot_boxes)), 4),
            "y_max": round(float(max(b[3] for b in foot_boxes)), 4),
        }
        margin = round(min(com[0] - support["x_min"], support["x_max"] - com[0],
                           com[1] - support["y_min"], support["y_max"] - com[1]), 4)

    probes = {}
    for joint in inv["joints"]:
        probes[joint["name"]] = {
            "gravity_torque": gravity_torque_profile(model, data, joint),
            "self_collision": self_collision_at_extremes(model, data, joint),
            "probe_positive": probe_joint_limit(model, data, joint, +1),
            "probe_negative": probe_joint_limit(model, data, joint, -1),
        }

    profile = {
        "stage": 1,
        "body_mjcf": str(mjcf),
        "inventory": inv,
        "nominal_standing": {
            "com_xyz_m": [round(float(v), 4) for v in com],
            "support_polygon_m": support,
            "com_margin_m": margin,
        },
        "joint_probes": probes,
        "notes": [
            "Declared limits come from the MJCF; probing verifies them and "
            "is the fallback when a body does not declare its own.",
            "No velocity limit is declared in this MJCF; peak_speed in the "
            "probe is what the PD drive reached, not an actuator limit.",
            "Actuator force limit is the ctrlrange clamp; forcerange is "
            "not limited separately in this MJCF.",
        ],
    }

    out_json = ROOT / "data" / f"{out_prefix}.json"
    out_json.write_text(json.dumps(profile, indent=2, ensure_ascii=False))

    lines = [
        "# Stage 1 body profile — inventory, declared limits, active probing",
        "",
        f"Body: `{mjcf}`. "
        f"Total mass {inv['total_mass_kg']} kg, {inv['n_dof']} DOF incl. freejoint, "
        f"sensors: {', '.join(inv['sensors']) or 'none'}.",
        "",
        f"Nominal standing CoM {profile['nominal_standing']['com_xyz_m']} m, "
        f"support polygon {support}, CoM margin {margin} m.",
        "",
        "| joint | axis | range (deg) | gravity torque peak (N·m) | reached + / − (rad) | blocking torque + / − (N·m) | self-collision at extremes |",
        "|---|---|---|---|---|---|---|",
    ]
    for joint in inv["joints"]:
        p = probes[joint["name"]]
        coll = p["self_collision"]
        coll_s = "; ".join(f"{k}: {', '.join(v)}" for k, v in coll.items() if v) or "none"
        lines.append(
            f"| {joint['name']} | {joint['axis']} | {joint['range_deg'][0]}…{joint['range_deg'][1]} "
            f"| {p['gravity_torque']['peak_abs_nm']} @ {p['gravity_torque']['peak_at_rad']} rad "
            f"| {p['probe_positive']['angle_reached_rad']} / {p['probe_negative']['angle_reached_rad']} "
            f"| {p['probe_positive']['torque_at_blocking_nm']} / {p['probe_negative']['torque_at_blocking_nm']} "
            f"| {coll_s} |"
        )
    lines += [
        "",
        "Actuator limits per joint are in the JSON (ctrl_range and "
        "force_range; position-actuator MJCFs declare torque in "
        "force_range, motor MJCFs in ctrl_range).",
        "",
        "Probing method: root pinned (suspended harness), other joints "
        "PD-hold home, probed joint ramped at 0.5 rad/s to 0.35 rad past "
        "its declared limit. Blocking onset = tracking error exceeds "
        "0.05 rad. Full feedback traces are summarised in the JSON; "
        "per-tick traces are collected in Stage 3 babbling, not here.",
        "",
        "Missing declared limits in this body: joint velocity limits, "
        "separate force limits, temperature/current limits. On a real "
        "body these come from the vendor spec first; probing is the "
        "fallback, at reduced speed/torque with a harness.",
    ]
    out_md = ROOT / "data" / f"{out_prefix}.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    print(f"total mass {inv['total_mass_kg']} kg, CoM {profile['nominal_standing']['com_xyz_m']}, margin {margin} m")
    for joint in inv["joints"]:
        p = probes[joint["name"]]
        print(f"{joint['name']}: range {joint['range_rad']} reached "
              f"+{p['probe_positive']['angle_reached_rad']} / {p['probe_negative']['angle_reached_rad']} "
              f"grav peak {p['gravity_torque']['peak_abs_nm']} Nm")


if __name__ == "__main__":
    main()
