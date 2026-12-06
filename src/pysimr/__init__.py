"""Simulation-based power analysis for mixed models (Python take on R's simr)."""

from .core import PowerResult, power_sim

__all__ = ["PowerResult", "power_sim"]
__version__ = "0.1.0"
