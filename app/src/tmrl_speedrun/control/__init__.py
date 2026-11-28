"""Fail-safe controller abstractions for mock and live Trackmania control."""

from tmrl_speedrun.control.base import ActionRateLimiter, Controller, RecordingController
from tmrl_speedrun.control.windows import (
    VGamepadActuator,
    VGamepadController,
    WindowsActuator,
    WindowsKeyboardController,
)

__all__ = [
    "ActionRateLimiter",
    "Controller",
    "RecordingController",
    "VGamepadActuator",
    "VGamepadController",
    "WindowsActuator",
    "WindowsKeyboardController",
]
