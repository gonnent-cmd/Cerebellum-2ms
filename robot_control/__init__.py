"""Biomimetic robot control-model training scaffold."""
from .model import CerebellarControlModel, bound_inverse_action, count_params

__all__ = ["CerebellarControlModel", "bound_inverse_action", "count_params"]
