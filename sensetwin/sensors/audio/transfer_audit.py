"""Optional, post-commit comparison with an independent mechanical ledger."""

from dataclasses import dataclass, replace
from math import fsum, isfinite
from numbers import Real

from .automatic_contact_solve import _checksum
from .pbr_engine.physics.prefix_balance import Interaction


@dataclass(frozen=True)
class TransferWindow:
    """Absolute session samples [start, stop) on substep boundaries."""

    start: int
    stop: int

    def __post_init__(self):
        if not 0 <= self.start < self.stop:
            raise ValueError("invalid transfer window")


def capture_id(binding):
    """Join one mechanical capture to the same frozen point evidence."""
    data = binding.contact_points()
    digest = None
    if "body_pose_pre" in data:
        digest = _checksum(data).tobytes().hex()
    return binding.sample_index, binding.capture_sequence, digest


@dataclass(frozen=True)
class MechanicalState:
    """Both bodies, including rotation and all other recoverable storage."""

    kinetic_j: float
    potential_j: float
    recoverable_j: float

    def terms(self):
        return self.kinetic_j, self.potential_j, self.recoverable_j


@dataclass(frozen=True, kw_only=True)
class MechanicalEvent:
    """Independent evidence for a complete, isolated Newton interaction.

    Supply capture_id for every intersecting capture in chronological order.
    The producer must establish isolation and completeness, including
    preload and work by actuators, supports and other external agents.
    Uncertainty bounds the full mechanical balance error in joules.
    Require frame="newton_world", work_convention="positive_into_system"
    and boundary="pair_including_recoverable_storage".
    """

    window: TransferWindow
    interaction: Interaction
    captures: tuple
    frame: str
    work_convention: str
    boundary: str
    measured: bool
    isolated: bool
    opening: MechanicalState
    closing: MechanicalState
    external_work_j: float
    uncertainty_j: float

    def comparable(self):
        return all((self.frame == "newton_world",
                    self.work_convention == "positive_into_system",
                    self.boundary == "pair_including_recoverable_storage",
                    self.isolated is True, self.measured is True,
                    _valid(self)))

    def mechanical_loss_j(self):
        return fsum((*self.opening.terms(), self.external_work_j,
                     *(-e for e in self.closing.terms())))


def _valid(event):
    states = event.opening, event.closing
    if not all(isinstance(s, MechanicalState) for s in states):
        return False
    values = (*event.opening.terms(), *event.closing.terms(),
              event.external_work_j, event.uncertainty_j)
    if not all(map(_finite, values)):
        return False
    return min(event.opening.kinetic_j, event.closing.kinetic_j,
               event.opening.recoverable_j, event.closing.recoverable_j,
               event.uncertainty_j) >= 0.


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    return isfinite(value)


class TransferExcess(AssertionError):
    """A completed interaction exceeded the independent upper bound."""

    def __init__(self, result):
        self.result = result
        super().__init__(f"{result['interaction']} excess vibration input "
                         f"{result['excess_j']} J exceeds tolerance "
                         f"{result['tolerance_j']} J")


@dataclass(frozen=True)
class TransferAudit:
    """Advance only the requested substeps on the staged history copy."""

    window: TransferWindow
    energy: object
    captures: tuple = ()
    interactions: frozenset = frozenset()
    measured: bool = True
    driven: bool = False
    end: int | None = None
    opening_modal_j: float = 0.
    opening_contact_j: float = 0.

    def advance(self, steps):
        current = self
        for item in steps:
            span = item.verified.span
            if self.window.start <= span.start < self.window.stop:
                current = current._record(item)
        return current

    def _record(self, item):
        step = item.verified
        binding = item.normals.binding
        row = binding.clock[step.trial.substep_index]
        report = getattr(step.measurement, "transmission", None)
        opening = self._opening(step, report)
        measured = all((self.measured, not row.faults, not row.predictions,
                        step.span.start == opening.end))
        return replace(
            opening, energy=self.energy.advance(step), end=step.span.stop,
            measured=measured, captures=self._captures(binding),
            driven=self.driven or bool(step.drives),
            interactions=self.interactions | _interactions(row, report))

    def _opening(self, step, report):
        if self.end is not None:
            return self
        contacts = report.opening.values() if report is not None else ()
        return replace(
            self, end=self.window.start,
            opening_modal_j=fsum(e for _, e in step.opening.banks),
            opening_contact_j=fsum(item.energy_j for item in contacts))

    def _captures(self, binding):
        if self.captures and self.captures[-1][0] == binding.sample_index:
            return self.captures
        return (*self.captures, capture_id(binding))

    def _matches(self, event):
        if not isinstance(event, MechanicalEvent):
            return False
        return all((self.measured, self.driven, self.window == event.window,
                    all(digest for _, _, digest in self.captures),
                    self.captures == event.captures,
                    tuple(self.interactions) == (event.interaction,),
                    event.comparable()))

    def metrics(self):
        modal, contact = self.opening_modal_j, self.opening_contact_j
        return dict(
            self.energy.metrics(modal, contact),
            opening_modal_j=modal, opening_contact_j=contact,
            modal_storage_change_j=self.energy.stored - modal,
            contact_storage_change_j=self.energy.contact_storage - contact)

    def check(self, event):
        try:
            return self._checked(event)
        except OverflowError:
            return dict(available=False, reason="numeric overflow")

    def _checked(self, event):
        if self.end != self.window.stop:
            return dict(available=False, reason="incomplete interval")
        totals = self.metrics()
        if not self._matches(event):
            return dict(totals, available=False,
                        reason="missing or incomparable evidence")
        return _compare(event, totals)


def _interactions(row, report):
    owners = {p.interaction for p in row.points}
    if report is not None:
        owners.update(t.link.event for t in report.opening.values())
    return owners


def _compare(event, totals):
    work = fsum((totals["input_work_j"], totals["parameter_work_j"]))
    loss = event.mechanical_loss_j()
    tolerance = fsum((event.uncertainty_j, totals["balance_tolerance_j"]))
    excess = fsum((work, -loss))
    result = dict(totals, available=True, interaction=event.interaction,
                  window=(event.window.start, event.window.stop),
                  captures=event.captures, uncertainty_j=event.uncertainty_j,
                  vibration_input_j=work, mechanical_loss_j=loss,
                  excess_j=excess, tolerance_j=tolerance)
    if excess > tolerance:
        raise TransferExcess(result)
    return result
