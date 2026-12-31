"""Simulator protocol. Any backend (MuJoCo, Isaac Sim, real robot in a
harness) must implement this interface so training / evaluation code
does not depend on the backend.

  reset() -> obs (89,)          # physical units, layout in model.INPUT_SLICES
  step(action) -> (obs, reward, done, info)
      action: (27,) bounded inverse action (same layout as model output)
      reward: float — task reward for this tick (e.g. velocity tracking
              minus energy minus fall penalty); the mock sim uses a
              simple standing / tracking reward
      done:   bool — episode ended (fall, timeout, joint-limit violation)
      info:   dict — at least {"prediction_error": float} when available
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Simulator(Protocol):
    def reset(self) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]: ...
