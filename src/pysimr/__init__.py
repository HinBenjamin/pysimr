"""Simulation-based power analysis for mixed models (Python take on R's simr)."""

from importlib.metadata import version

from .core import PowerResult, power_sim

__all__ = ["PowerResult", "power_sim"]
__version__ = version("pysimr")
