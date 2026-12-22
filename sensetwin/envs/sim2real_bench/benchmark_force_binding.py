"""Select and cache one normal-force batch for the live Bench monitors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sensetwin.sim.backends.newton_pair_batch import PairNormalForceBatch


def _modified(selector: Any) -> bool:
    # Native selectors are fresh tensors. Inference tensors have no
    # version counter and rely on the static selector contract.
    return not selector.is_inference() and selector._version != 0


def _signature(monitor: Any) -> tuple | None:
    from sensetwin.sim.backends.newton_pair_force import PairNormalForce

    if type(monitor) is not PairNormalForce:
        return (id(monitor),)
    if any(map(_modified, (monitor.first, monitor.second, monitor.world))):
        # A changed world map can invalidate the shared layout bounds.
        return None
    return (
        id(monitor),
        id(PairNormalForce.read),
        "read" in vars(monitor),
        id(monitor.manager),
        monitor.num_envs,
        monitor.device,
        id(monitor.first),
        id(monitor.second),
        id(monitor.world),
    )


def _bind(monitors: tuple, signatures: tuple) -> PairNormalForceBatch | None:
    from sensetwin.sim.backends.newton_pair_batch import (
        PairNormalForceBatch,
        can_batch,
    )

    if None not in signatures and can_batch(monitors):
        return PairNormalForceBatch(monitors)
    return None


class ForceBinding:
    """Keep columns in pair order followed by pad order."""

    reason: str | None
    _batch: PairNormalForceBatch | None

    def __init__(self) -> None:
        self._clear("empty")

    def _clear(self, reason: str) -> None:
        self._key = None
        self._monitors = ()
        self._batch = None
        self.reason = reason

    @property
    def path(self) -> str:
        return "individual" if self._batch is None else "batch"

    def select(
        self,
        enabled: bool,
        pairs: dict[str, Any],
        pads: dict[str, Any],
    ) -> PairNormalForceBatch | None:
        if not enabled:
            self._clear("disabled")
            return None
        monitors = (*pairs.values(), *pads.values())
        if not monitors:
            self._clear("empty")
            return None
        signatures = tuple(map(_signature, monitors))
        return self._resolve((tuple(pairs), tuple(pads)), signatures, monitors)

    def _resolve(
        self, names: tuple, signatures: tuple, monitors: tuple
    ) -> PairNormalForceBatch | None:
        key = (names, signatures)
        if key != self._key:
            self._batch = _bind(monitors, signatures)
            # Keep identities alive even for a cached fallback.
            self._monitors = monitors
            self._key = key
            self.reason = None if self._batch is not None else "incompatible"
        return self._batch
