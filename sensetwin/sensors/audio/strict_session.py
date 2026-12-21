"""Render one complete control interval using only measured point drives."""

from dataclasses import dataclass
from operator import attrgetter
from math import fsum

import numpy as np

from . import rigid_work
from .audio_entry import require_omni
from .automatic_contact_point_scene import render_measured_interval
from .pbr_engine.core.constants import SR
from .pbr_engine.render.session import RenderSession
from .system_audit import SystemAudit
from .transfer_audit import TransferAudit, TransferWindow


@dataclass(frozen=True)
class StrictRenderer:
    """Share only the NativeBatch between independent episode sessions.

    For an isolated event set debug_transfer=TransferWindow(start, stop).
    After publication call session.renderer.check_transfer(event) with an
    independent MechanicalEvent for those absolute session samples.
    With audit_systems=True, inspect session.renderer.systems.rows and
    call session.renderer.check_systems() after publication.
    """

    batch: object
    rigid_work: str = 'off'
    debug_transfer: TransferWindow | None = None
    audit_systems: bool = False


def acquisition_input(source, pressure):
    if isinstance(source, PointHistory):
        return source.acquisition_pa
    return pressure


def feature_session(renderer, channels, models=()):
    source = session_renderer(renderer)
    if getattr(source, "exposes_pressure_pa", False) is not True:
        raise ValueError("renderer must supply unclipped pressure in Pa")
    _configure(source, models)
    return RenderSession(source, ".", channels=channels)


def _configure(source, models):
    if isinstance(source, PointHistory):
        source.models = models
        return
    for model in models:
        require_omni(model)


def session_renderer(renderer):
    if isinstance(renderer, StrictRenderer):
        return PointHistory(renderer.batch, renderer.rigid_work,
                            renderer.debug_transfer, renderer.audit_systems)
    return renderer


class PointHistory:
    """A shallow trial copy keeps the immutable opening until acceptance."""

    exposes_pressure_pa = True
    previous = None
    energy = None
    models = ()

    def __init__(self, batch, level='off', debug_transfer=None,
                 audit_systems=False):
        self.report = rigid_work.begin(level)
        self.systems = SystemAudit() if audit_systems else None
        self.batch = batch
        self.transfer = None
        if debug_transfer is not None:
            self.transfer = TransferAudit(debug_transfer, PointEnergy())

    def check_transfer(self, evidence=None):
        """Explicit post-commit debug assertion on an isolated event."""
        if self.transfer is None:
            return dict(available=False, reason="disabled")
        return self.transfer.check(evidence)

    def check_systems(self):
        """Check all observed component balances after commit."""
        if self.systems is None:
            return dict(available=False, reason="disabled")
        return self.systems.check()

    def render(self, window, position, channels):
        obs = window.observation
        if position != window.start_sample:
            raise ValueError("nonconsecutive point interval")
        if len(obs.microphones) != channels:
            raise ValueError("inconsistent point channel count")
        steps = render_measured_interval(
            self.batch, obs, previous=self.previous,
            observation_start_s=position / SR)
        world = obs.point_bindings[0].context.world
        keys = tuple((world, mic.id) for mic in obs.microphones)
        pressure = _pressure(steps, keys, position, window.stop_sample)
        self.acquisition_pa = _signal(
            obs, self.models, steps, keys, pressure, position)
        self._balance(steps, position)
        self._record(obs, steps)
        self.previous = steps[-1]
        return pressure

    def _balance(self, steps, position):
        self.energy = _energy(self.energy, steps, position)
        if self.systems is not None:
            self.systems = self.systems.advance(steps, PointEnergy())

    def _record(self, obs, steps):
        if self.report is not None:
            self.report = self.report.advance(obs.point_bindings)
        if self.transfer is not None:
            self.transfer = self.transfer.advance(steps)


def _indices(obs, models):
    actual = tuple(m.model.polar_pressure for m in obs.microphones)
    if actual != tuple(m.polar_pressure for m in models):
        raise ValueError("inconsistent microphone polar response")
    return [i for i, value in enumerate(actual) if value != 1]


def _signal(obs, models, steps, keys, raw, start):
    if not models:
        return raw
    indices = _indices(obs, models)
    if not indices:
        return raw
    selected = tuple(keys[i] for i in indices)
    signal = raw.copy()
    signal[indices] = _pressure(
        steps, selected, start, start + raw.shape[1], select=_weighted)
    return signal


def _pressure(steps, keys, start, stop, *, select=attrgetter("pressure")):
    out = np.empty((len(keys), stop - start))
    cursor = start
    for item in steps:
        step = item.verified
        end = step.span.stop
        _check_span(step.span, cursor)
        data = select(step)
        _write(out[:, cursor - start:end - start], keys, data)
        cursor = end
    if cursor != stop:
        raise ValueError("incomplete point pressure")
    return out


def _weighted(step):
    data = getattr(step, "weighted", None)
    if not data:
        raise ValueError("directional microphone requires arrival directions")
    return data


def _check_span(span, cursor):
    if span.start != cursor or span.stop <= cursor:
        raise ValueError("nonconsecutive point pressure")


def _write(block, keys, pressure):
    if set(keys) != pressure.keys():
        raise ValueError("inconsistent point microphones")
    values = np.stack([pressure[key] for key in keys])
    if values.shape != block.shape:
        raise ValueError("incomplete point channels")
    block[:] = values


@dataclass(frozen=True)
class PointEnergy:
    normal: float = 0.
    friction: float = 0.
    radiation: float = 0.
    loss: float = 0.
    stored: float = 0.
    tolerance: float = 0.
    parameter: float = 0.
    contact_loss: float = 0.
    contact_storage: float = 0.

    def advance(self, step):
        report = getattr(step.measurement, "transmission", None)
        return self.accumulate(step.measurement.banks,
                               dict(step.opening.banks), report)

    def accumulate(self, banks, opening, report):
        values = tuple(m for _, m in banks)
        normal, friction = _external(values, report)
        parameter, loss, stored = _contacts(report)
        bound = fsum(_bound(opening[k], m) for k, m in banks)
        contact_bound = 2e-11 * max(abs(parameter), loss, stored)
        return PointEnergy(
            self.normal + normal, self.friction + friction,
            self.radiation + fsum(m.radiated_j for m in values),
            self.loss + fsum(m.loss_j for m in values),
            fsum(m.stored_j for m in values),
            self.tolerance + bound + contact_bound,
            self.parameter + parameter, self.contact_loss + loss, stored)

    def metrics(self, opening_modal_j=0., opening_contact_j=0.):
        total = self.normal + self.friction
        residual = fsum((total, self.parameter, -self.radiation, -self.loss,
                         -self.stored, -self.contact_loss,
                         -self.contact_storage, opening_modal_j,
                         opening_contact_j))
        return dict(
            input_work_j=total, normal_input_work_j=self.normal,
            friction_input_work_j=self.friction,
            parameter_work_j=self.parameter,
            contact_loss_j=self.contact_loss,
            contact_storage_j=self.contact_storage,
            radiated_energy_j=self.radiation, loss_energy_j=self.loss,
            unradiated_energy_j=self.stored,
            energy_balance_residual_j=residual,
            balance_tolerance_j=self.tolerance)


def _external(values, report):
    if report is not None:
        rows = report.external.values()
        return fsum(v for r in rows for v in r[::2, -1]), fsum(
            v for r in rows for v in r[1::2, -1])
    work = tuple(w for m in values for _, w in m.sources)
    return fsum(w.normal_j for w in work), fsum(w.friction_j for w in work)


def _contacts(report):
    if report is None:
        return 0., 0., 0.
    stored = fsum(item.energy_j for item in report.closing.values())
    return report.parameter_j, report.loss_j, stored


def _bound(opening, modal):
    from .pbr_engine.physics.prefix_balance import _tolerance

    terms = [opening, modal.stored_j, modal.radiated_j, modal.loss_j]
    for _, work in modal.sources:
        terms.extend(work)
    return _tolerance(terms)


def _energy(previous, steps, position):
    current = PointEnergy() if position == 0 else previous
    for item in steps:
        current = _advance(current, item.verified)
    return current


def _advance(current, verified):
    if current is None or not hasattr(verified, "measurement"):
        return None
    return current.advance(verified)
