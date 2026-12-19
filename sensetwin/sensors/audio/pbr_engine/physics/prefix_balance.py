"""Causal CPU feasibility test for fixed, jointly measured contact drives."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum, inf, isfinite
from typing import NamedTuple

from ..core.point_binding import Binding, Step
from .geometry_tolerance import tolerances
from .pair_prefix import carry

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
    unallocated: tuple[tuple[Interaction, float], ...] = ()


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
    _reference: tuple = field(default=(), init=False, repr=False,
                              compare=False)


class Infeasible(ValueError):
    """The supplied drives require a new physical solve."""


def advance(state: State, binding: Binding, trial: Trial) -> State:
    """Consume exactly one completed step, publishing only a joint success."""
    result, constraints = assess(state, binding, trial)
    for (event, mechanism), (excess, tolerance) in constraints.items():
        if excess > tolerance:
            raise Infeasible(
                f"{event} {mechanism} exceeds work by {excess} J "
                f"(tolerance {tolerance} J)")
    return result


def assess(state: State, binding: Binding, trial: Trial):
    """Return an uncommitted proposal and signed work residuals in J."""
    result, checks = constraints(state, binding, trial)
    return result, {key: check.evaluate() for key, check in checks.items()}


class Check(NamedTuple):
    signed: tuple[float, ...]
    positive: tuple[float, ...] = ()
    strict: bool = True
    local_j: float = 0.
    additions: tuple[float, ...] | None = None

    def evaluate(self):
        if self.additions is not None and max(self.additions) <= 0:
            return 0., 0.
        terms = self.signed + tuple(max(0., x) for x in self.positive)
        return fsum(terms), self.local_j if self.strict else _tolerance(terms)


def constraints(state, binding, trial):
    """Keep bank contributions separate for piecewise quadratic search."""
    step = _current(state, binding, trial)
    coupled = _verified(binding, step)
    work = _rigid(step)
    contacts = _unique(trial.contacts)
    if work.keys() != contacts.keys():
        raise ValueError("expected one claim per current interaction")
    sources = {event: {} for event in work}
    checks = {}
    banks = _modal(state, trial, sources, coupled, checks)
    limits = tolerances(binding, coupled, step.faces)
    _events(state, contacts, work, sources, coupled, checks, limits)
    storage = tuple((key, c.compression_j) for key, c in contacts.items()
                    if c.compression_j)
    remaining = carry(_unique(state.unallocated), state, binding, trial,
                      coupled, checks)
    return State(step.end_s, banks, storage, remaining), checks


def _current(state, binding, trial):
    step = _completed(binding, trial)
    if step.substep_index != trial.substep_index:
        raise ValueError("misaligned substep")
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


def _verified(binding, step):
    if not step.coupled_solves:
        return {}
    points = _participants(step)
    claims = _unique(tuple((c.interaction, c) for c in step.coupled_solves))
    for key, claim in claims.items():
        _scope(binding, step, claim)
        _coverage(points[key], claim)
    return claims


def _participants(step):
    points = defaultdict(list)
    for point in step.points:
        if point.participates:
            points[point.interaction].append(point)
    return points


def _scope(binding, step, claim):
    clock = (step.substep_index, step.start_s, step.end_s)
    if clock != (claim.substep_index, claim.start_s, claim.end_s):
        raise ValueError("stale coupled solve")
    capture = binding.sample_index, binding.capture_sequence
    if capture != (claim.sample_index, claim.capture_sequence):
        raise ValueError("wrong coupled capture")
    _identity(claim.solve_id)


def _identity(solve_id):
    if not isinstance(solve_id, str) or not solve_id.strip():
        raise ValueError("missing coupled solve identity")


def _coverage(points, claim):
    if not points or tuple(points) != claim.points:
        raise ValueError("incomplete coupled solve")
    _owners(points, claim.interaction[0])


def _owners(points, world):
    if len({p.owner for p in points}) != 1:
        raise ValueError("ambiguous coupled owners")
    owner = points[0].owner
    if owner is not None and owner.world != world:
        raise ValueError("wrong coupled owner world")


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


def _modal(state, trial, work, coupled, checks):
    opening = _unique(state.banks)
    banks = _unique(trial.banks)
    if opening.keys() != banks.keys():
        raise ValueError("incomplete bank coverage")
    for key, modal in banks.items():
        terms = _attribute(key, modal, work)
        _balance(opening[key], modal, terms)
        _withdrawals(key, opening[key], modal, coupled, checks)
    return tuple((key, m.stored_j) for key, m in banks.items())


def _withdrawals(key, opening, modal, coupled, checks):
    items = sorted(modal.sources)
    if any(event in coupled for event, _ in items):
        draws = tuple(-fsum(w) for _, w in items)
        checks[key, "withdrawals"] = Check((-opening,), draws)


def _attribute(key, modal, work):
    terms = []
    for event, source in _unique(modal.sources).items():
        if event not in work or event[0] != key[0]:
            raise ValueError("unbound modal source")
        work[event][key] = source
        terms.extend(map(_signed, source))
    return terms


def _balance(opening, modal, terms):
    # Match the native shared-work prefix regression's FP64 error bound.
    terms.append(_energy(opening))
    terms.extend(-_energy(e) for e in (
        modal.stored_j, modal.radiated_j, modal.loss_j))
    if abs(fsum(terms)) > _tolerance(terms):
        raise ValueError("unbalanced modal bank")


def _events(state, contacts, work, sources, coupled, checks, limits):
    opening = _unique(state.compression)
    if not opening.keys() <= contacts.keys():
        raise ValueError("unreleased contact storage at separation")
    for event, contact in contacts.items():
        previous = _energy(opening.get(event, 0.))
        stored = _energy(contact.compression_j)
        air = contact.direct_air_j
        outputs = ((stored, _energy(air.normal_j)),
                   (_energy(air.friction_j),))
        modal = [w for _, w in sorted(sources[event].items())]
        checks.update(_residuals(event, work[event], modal, previous,
                                 outputs, event in coupled))
    _friction_limits(checks, limits)


def _friction_limits(checks, limits):
    for event, amount in limits.items():
        key = event, "friction"
        cap = checks[key]
        checks[event, "friction air"] = Check(cap.signed)
        checks[key] = cap._replace(local_j=amount)


def _residuals(event, rigid, modal, previous, outputs, coupled):
    joint = []
    channels = []
    storage = ((-previous,), ())
    for i, name in enumerate(("normal", "friction")):
        inputs = tuple(w[i] for w in rigid) + storage[i]
        sources = tuple(w[i] for w in modal)
        terms = inputs + sources + outputs[i]
        joint.extend(terms)
        check = Check(terms, strict=False)
        if coupled:
            debit = min(0., fsum(inputs))
            check = Check((debit,) + outputs[i], sources)
        channels.append(((event, name), check))
    yield (event, "joint"), Check(tuple(joint), strict=coupled)
    yield from channels


def _tolerance(terms):
    return 2e-11 * max(map(abs, terms))
