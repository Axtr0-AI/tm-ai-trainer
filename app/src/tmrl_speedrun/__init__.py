"""Pure-RL Trackmania single-map speedrunning research platform."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("trackmania-rl-speedrun")
except PackageNotFoundError:  # source checkout without installation
    __version__ = "0.1.0"

__all__ = ["__version__"]

