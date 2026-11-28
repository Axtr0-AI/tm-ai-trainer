"""The same learner, with its safety checks read back from the graphics card in groups.

``SACLearner`` checks after nearly every step of an update that its numbers are still
finite, and each check waits for the graphics card to hand one answer back. Measured on the
league's GPU (RX 7900 XTX through WSL, 2026-11-17) one update at batch 4096 made 103 such
read-backs at about 0.15 ms each: 15 of the update's 26 ms, with the arithmetic itself a
small part of the rest.

Here a check only notes what to look at. The notes are read back together: once before
each optimizer step, so that a bad number still stops the update before anything is learned
from it, and once at the end. An update does the same arithmetic in the same order and
raises the same error for the same fault; only the number of waits changes.

Only the quantile update (the one the leagues use) is grouped. Every other kind of update,
and every check made outside ``update``, runs exactly as in ``SACLearner``.
"""

from __future__ import annotations

from typing import Any

from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics
from tmrl_speedrun.replay import ReplayBatch

# The checks that come directly before an optimizer step in the quantile update. Reaching
# one reads back everything noted so far, so nothing unchecked is ever stepped on.
CHECKS_BEFORE_A_STEP = frozenset({"critic gradient norm", "actor loss"})
GRADIENT_CHECKS_BEFORE_A_STEP = frozenset({"entropy temperature"})


class LeanSACLearner(SACLearner):
    """``SACLearner`` whose finite checks wait for the graphics card a few times per update
    instead of once per tensor."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._noted: list[tuple[str, Any]] = []
        self._grouping = False
        self.read_backs = 0  # grouped read-backs made so far (for tests and timing)

    def update(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        if self.crossq or not self.distributional:
            return super().update(batch, generator=generator)
        self._noted = []
        self._grouping = True
        try:
            metrics = super().update(batch, generator=generator)
            self._read_back()
        finally:
            self._grouping = False
            self._noted = []
        return metrics

    def _require_finite(self, name: str, *tensors: Any) -> None:
        if not self._grouping:
            super()._require_finite(name, *tensors)
            return
        message = f"non-finite {name} in {self.config.name} update"
        isfinite = self.torch.isfinite
        self._noted.extend((message, isfinite(tensor).all()) for tensor in tensors)
        if name in CHECKS_BEFORE_A_STEP:
            self._read_back()

    def _require_finite_gradients(self, name: str, parameters: Any) -> None:
        if not self._grouping:
            super()._require_finite_gradients(name, parameters)
            return
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        message = f"missing or non-finite {name} gradients"
        if not gradients:
            raise FloatingPointError(message)
        isfinite = self.torch.isfinite
        self._noted.extend((message, isfinite(gradient).all()) for gradient in gradients)
        if name in GRADIENT_CHECKS_BEFORE_A_STEP:
            self._read_back()

    def _read_back(self) -> None:
        """Wait for the graphics card once for every check noted since the last time, and
        raise for the first one that failed, in the order the checks were made."""

        if not self._noted:
            return
        noted, self._noted = self._noted, []
        flags = self.torch.stack([flag for _message, flag in noted])
        self.read_backs += 1
        if bool(flags.all().item()):
            return
        for (message, _flag), passed in zip(noted, flags.tolist(), strict=True):
            if not passed:
                raise FloatingPointError(message)
