"""Simulator interface + mock simulator + MuJoCo backend.

The training pipeline only depends on the `Simulator` protocol in
interface.py: reset() -> obs, step(action) -> (obs, reward, done, info).
The mock simulator in mock_sim.py implements the protocol with a
simple CPG-driven dynamics sketch so the whole pipeline runs with no
external simulator installed. It is NOT a physics engine.
The MuJoCo backend in mujoco_sim.py implements the same protocol with
real physics for the 12-DOF example biped (sim/biped12.xml); Isaac
Sim/Lab is still a stub (isaac_stub.py).
"""
