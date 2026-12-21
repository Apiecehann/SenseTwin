"""Read-only balances of the components active in each point substep."""

from dataclasses import dataclass
from math import fsum, isfinite

from .pbr_engine.render.native_linear import _groups
from .pbr_engine.render.transmission import Transmission

_EVIDENCE_ERRORS = (ArithmeticError, AttributeError, LookupError, TypeError,
                    ValueError)


@dataclass(frozen=True)
class SystemBalance:
    """One physical component, or a spring released at the opening."""

    span: slice
    banks: tuple
    contacts: tuple
    opening_modal_j: float
    opening_contact_j: float
    energy: object
    nonnegative: bool

    def metrics(self):
        return self.energy.metrics(self.opening_modal_j,
                                   self.opening_contact_j)

    @property
    def passed(self):
        terms = self.metrics()
        residual = abs(terms["energy_balance_residual_j"])
        return self.nonnegative and residual <= terms["balance_tolerance_j"]


class SystemImbalance(AssertionError):
    """Raised only by an explicit check after publication."""

    def __init__(self, row):
        self.row = row
        super().__init__(f"unbalanced point system {row}")


@dataclass(frozen=True)
class SystemAudit:
    """Keep the latest block and bounded evidence across trial copies."""

    rows: tuple = ()
    checked: int = 0
    failed: int = 0
    first_failure: SystemBalance | None = None
    unavailable: int = 0
    closing: tuple | None = None

    def advance(self, steps, empty):
        rows = []
        closing = self.closing
        missing = self.unavailable
        for item in steps:
            current, closing = _audit(item.verified, closing, empty)
            missing += not current or None in current
            rows.extend(r for r in current if r is not None)
        failures = [row for row in rows if not row.passed]
        first = self.first_failure or next(iter(failures), None)
        return SystemAudit(
            tuple(rows), self.checked + len(rows), self.failed + len(failures),
            first, missing, closing)

    def check(self):
        if self.first_failure is not None:
            raise SystemImbalance(self.first_failure)
        if self.unavailable or not self.checked:
            return dict(available=False, reason="incomplete system evidence")
        return dict(available=True, checked=self.checked)


def _audit(step, prior, empty):
    try:
        return _interval(step, prior, empty)
    except _EVIDENCE_ERRORS:
        # A diagnostic gap cannot reject an already solved trajectory.
        return (), None


def _interval(step, prior, empty):
    opening = _unique(step.opening.banks)
    banks = _unique(step.measurement.banks)
    report = getattr(step.measurement, "transmission", None)
    if opening.keys() != banks.keys():
        raise ValueError("incomplete bank coverage")
    contacts = {} if report is None else _storage(report.opening)
    _continuity(step.span.start, prior, opening, contacts)
    rows = tuple(_rows(step.span, banks, opening, report, empty))
    return rows, _closing(step.span.stop, banks, report)


def _closing(stop, banks, report):
    stored = {k: m.stored_j for k, m in banks.items()}
    contacts = {} if report is None else _storage(report.closing)
    return stop, stored, contacts


def _unique(items):
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("duplicate bank")
    return values


def _storage(contacts):
    return {key: state.energy_j for key, state in contacts.items()}


def _continuity(start, prior, opening, contacts):
    if prior is None:
        return
    if prior != (start, opening, contacts):
        raise ValueError("missing carried storage")


def _rows(span, banks, opening, report, empty):
    if report is None:
        for k in sorted(banks):
            yield _balance(span, {k: banks[k]}, opening, None, empty)
        return
    yield from _linked(span, banks, opening, report, empty)


def _linked(span, banks, opening, report, empty):
    links = _links(banks, report)
    # Group only current links, even when native packing spans later joins.
    for keys in _groups(banks, (links,)):
        selected = {k: banks[k] for k in keys}
        local = _component(selected, report)
        yield _balance(span, selected, opening, local, empty)
    released = report.opening.keys() - links.keys()
    for k in sorted(released):
        local = Transmission({k: report.opening[k]})
        yield _balance(span, {}, opening, local, empty)


def _links(banks, report):
    if not report.external.keys() <= banks.keys():
        raise ValueError("unknown external work")
    return {k: t.link for k, t in report.traces.items()}


def _external(span, banks, report):
    if report is None:
        return
    width = span.stop - span.start
    valid = (report.external[k].shape == (2 * len(m.sources), width)
             for k, m in banks.items())
    if not all(valid):
        raise ValueError("incomplete external work")


def _component(banks, report):
    traces = {k: t for k, t in report.traces.items()
              if t.link.pickup.keys() <= banks.keys()}
    opening = {k: report.opening[k] for k in traces if k in report.opening}
    external = {k: report.external[k] for k in banks if k in report.external}
    return Transmission(opening, traces, external)


def _nonnegative(banks, opening, report):
    for k, m in banks.items():
        if min(opening[k], m.stored_j, m.loss_j, m.radiated_j) < 0.:
            return False
    return _contact_signs(report)


def _contact_signs(report):
    if report is None:
        return True
    return all(t.loss_j >= 0. for t in report.traces.values())


def _balance(span, banks, opening, report, empty):
    try:
        _external(span, banks, report)
        return _evaluate(span, banks, opening, report, empty)
    except _EVIDENCE_ERRORS:
        # Independent systems with complete evidence are still auditable.
        return None


def _evaluate(span, banks, opening, report, empty):
    contacts = ()
    initial = 0.
    if report is not None:
        contacts = tuple(sorted(report.opening.keys() | report.traces.keys()))
        initial = fsum(_storage(report.opening).values())
    energy = empty.accumulate(banks.items(), opening, report)
    modal = fsum(opening[k] for k in banks)
    row = SystemBalance(span, tuple(banks), contacts, modal, initial, energy,
                        _nonnegative(banks, opening, report))
    if not all(map(isfinite, row.metrics().values())):
        raise ValueError("nonfinite system evidence")
    return row
