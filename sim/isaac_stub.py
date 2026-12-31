"""Isaac Sim / Isaac Lab backend — STUB, not implemented.

Integration point: implement the Simulator protocol (sim/interface.py)
on top of Isaac Lab's ManagerBasedRLEnv (or Isaac Gym) for the target
robot's USD model, with the same 89-dim obs / 27-dim action mapping
as sim/mujoco_stub.py. Isaac Lab is the preferred backend for the
world-model RL stage (Stage 4 in TRAINING_PLAN.md) because it supports
massively parallel environments.

Install: Isaac Sim + Isaac Lab per NVIDIA docs, then replace
NotImplementedError below. Do NOT attempt to run training against this stub.
"""


def load_isaac_sim(usd_path: str, **kwargs):
    raise NotImplementedError(
        "Isaac Sim backend not implemented. Provide the robot USD model and "
        "implement sim/interface.py on top of Isaac Lab (see this file's docstring)."
    )
