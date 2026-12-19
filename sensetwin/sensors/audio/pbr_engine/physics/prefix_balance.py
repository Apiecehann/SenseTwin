"""Causal CPU feasibility test for fixed, jointly measured contact drives."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, inf, isfinite
from typing import NamedTuple

from ..core.point_binding import Binding, Step

Interaction = tuple[int, tuple[int, int]]
Bank = tuple[int, str]  # world and physical bank identity


class Work(NamedTuple):
    normal_j: float
    friction_j: float


@dataclass(frozen=True, slots=True)
class State:
    time_s: float
    banks: tuple[tuple[Bank, float], ...]
    compression: tuple[tuple[Interaction, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Modal:
    """One interval of the shared trajectory, in joules."""

    stored_j: float
    radiated_j: float
    loss_j: float
    sources: tuple[tuple[Interaction, Work], ...] = ()


@dataclass(frozen=True, slots=True)
class Contact:
    compression_j: float
    direct_air_j: Work = Work(0., 0.)


@dataclass(frozen=True, slots=True)
class Trial:
    substep_index: int
    end_s: float
    banks: tuple[tuple[Bank, Modal], ...]
    contacts: tuple[tuple[Interaction, Contact], ...]


class Infeasible(ValueError):
    """The supplied drives require a new physical solve."""


def advance(state: State, binding: Binding, trial: Trial) -> State:
    """Consume exactly one completed step, publishing only a joint success."""
    result, constraints = assess(state, binding, trial)
    for (event, mechanism), (excess, tolerance) in constraints.items():
        if excess > tolerance:
            raise Infeasible(
                f"{event} {mechanism} exceeds work by {excess} J")
    return result


def assess(state: State, binding: Binding, trial: Trial):
    """Return an uncommitted proposal and signed work residuals in J."""
    step = _current(state, binding, trial)
    work = _rigid(step)
    contacts = _unique(trial.contacts)
    if work.keys() != contacts.keys():
        raise ValueError("expected one claim per current interaction")
    banks = _modal(state, trial, work)
    constraints = _events(state, contacts, work)
    storage = tuple((key, c.compression_j) for key, c in contacts.items()
                    if c.compression_j)
    return State(step.end_s, banks, storage), constraints


def _current(state, binding, trial):
    step = _completed(binding, trial)
    if (state.time_s, trial.end_s) != (step.start_s, step.end_s):
        raise ValueError("discontinuous clock")
    return step


def _completed(binding, trial):
    if not 0 <= trial.substep_index < len(binding.clock):
        raise ValueError("unknown substep")
    step = binding.clock[trial.substep_index]
    if not -inf < step.start_s < step.end_s < inf:
        raise ValueError("invalid substep")
    return step


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate claim")
    return result


def _energy(value):
    if not 0 <= value < inf:
        raise ValueError("invalid energy")
    return value


def _signed(value):
    if not isfinite(value):
        raise ValueError("invalid work")
    return value


def _rigid(step: Step):
    work = defaultdict(list)
    points = _unique(tuple((p.ordinal, p) for p in step.points))
    for point in points.values():
        if point.participates:
            work[point.interaction].append(_point_work(point))
    return dict(work)


def _point_work(point):
    normal, *friction = map(_signed, point.signed_work_j)
    if point.status == "normal_only":
        friction = [max(0., value) for value in friction]
    return Work(normal, fsum(friction))


def _modal(state, trial, work):
    opening = _unique(state.banks)
    banks = _unique(trial.banks)
    if opening.keys() != banks.keys():
        raise ValueError("incomplete bank coverage")
    for key, modal in banks.items():
        terms = _attribute(key, modal, work)
        _balance(opening[key], modal, terms)
    return tuple((key, m.stored_j) for key, m in banks.items())


def _attribute(key, modal, work):
    terms = []
    for event, source in _unique(modal.sources).items():
        if event not in work or event[0] != key[0]:
            raise ValueError("unbound modal source")
        work[event].append(source)
        terms.extend(map(_signed, source))
    return terms


def _balance(opening, modal, terms):
    # Match the native shared-work prefix regression's FP64 error bound.
    terms.append(_energy(opening))
    terms.extend(-_energy(e) for e in (
        modal.stored_j, modal.radiated_j, modal.loss_j))
    if abs(fsum(terms)) > _tolerance(terms):
        raise ValueError("unbalanced modal bank")


def _events(state, contacts, work):
    opening = _unique(state.compression)
    if not opening.keys() <= contacts.keys():
        raise ValueError("unreleased contact storage at separation")
    constraints = {}
    for event, contact in contacts.items():
        previous = _energy(opening.get(event, 0.))
        stored = _energy(contact.compression_j)
        air = contact.direct_air_j
        constraints.update(_residuals(event, work[event], previous,
                                      stored, air))
    return constraints


def _residuals(event, work, previous, stored, air):
    normal = [w.normal_j for w in work]
    friction = [w.friction_j for w in work]
    normal.extend((-previous, stored, _energy(air.normal_j)))
    friction.append(_energy(air.friction_j))
    yield (event, "joint"), _residual(normal + friction)
    yield (event, "normal"), _residual(normal)
    yield (event, "friction"), _residual(friction)


def _residual(terms):
    return fsum(terms), _tolerance(terms)


def _tolerance(terms):
    return 2e-11 * max(map(abs, terms))
