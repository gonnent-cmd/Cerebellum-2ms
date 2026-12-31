"""MuJoCo backend — IMPLEMENTED (was a stub until 2026-12-11).

The real implementation lives in sim/mujoco_sim.py (MuJoCoBipedSim,
12-DOF example biped, sim/biped12.xml). This module only re-exports
it so older imports keep working.
"""
from .mujoco_sim import MuJoCoBipedSim, load_mujoco_sim

__all__ = ["MuJoCoBipedSim", "load_mujoco_sim"]
