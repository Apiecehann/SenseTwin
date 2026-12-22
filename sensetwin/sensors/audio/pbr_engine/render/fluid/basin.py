"""Fluid basin stir rendering."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from typing import Any
from ...core.filters import butter, sosfilt

from ...core.constants import SR
from ...core.observation import CausalSceneObservation
from ..pressure_budget import source_report, radiated_energy
from ..kernels.fluid import film_drain
from ..kernels.modes import (
    current_listener, listener_anchor, project_source,
    signed_pressure,
)
from .basin_bed import _basin_bed
from .basin_parts import (
    _basin_cavities,
    _basin_meta,
    _basin_native,
    _basin_run,
    _basin_spray,
    _basin_wall,
    _fluid_scales,
)


def _continuous(run):
    lift = run.obs.fluid_submode == "viscous_lift"
    if lift:
        return film_drain(run.obs, SR)
    _basin_cavities(run)
    return _basin_spray(run), 0


def _voice(mix, run):
    native = _basin_native(mix, run)
    lowpass = butter(2, max(220., run.cutoff), fs=SR, output="sos")
    return run.transfer * sosfilt(lowpass, native)


def _marked(mix, run):
    if not run.obs.droplet_events:
        return run.zero
    # Keep independently supplied drop excitations off the jet voice.
    drops = replace(run, jet=False, drops=run.obs.droplet_events)
    return _voice(mix, drops)


def _primary_voice(mix, run):
    if any((run.jet, run.drops, not run.obs.droplet_events)):
        return _voice(mix, run)
    return run.zero


def _tracks(mix, run):
    _basin_wall(mix, run)
    surface, count = _continuous(run)
    drops = _marked(mix, run)
    if run.obs.fluid_submode == "viscous_lift":
        return surface, run.zero, drops, count
    voice = _primary_voice(mix, run)
    bed = _basin_bed(run)
    if run.gentle:
        return signed_pressure((surface, voice, bed)), run.zero, drops, 0
    return signed_pressure((surface, voice)), bed, drops, 0


def _audit(run, primary, auxiliary, drops, source):
    """Measure before propagation and before discrete solid contacts."""
    marked = any(0 <= d[0] < len(source)/SR for d in run.obs.droplet_events)
    lift = run.obs.fluid_submode == "viscous_lift"
    energy = radiated_energy(primary)
    return {
        "primary_work_j": float(run.power.sum())/SR,
        "auxiliary_work_j": float(run.aux.sum())/SR,
        "droplet_work_j": None if marked else 0.,
        "film_radiated_j": energy if lift else 0.,
        "primary_radiated_j": energy,
        "auxiliary_radiated_j": radiated_energy(auxiliary),
        "droplet_radiated_j": radiated_energy(drops),
        "radiated_j": radiated_energy(source),
    }


class FluidBasinMixin:
    def _render_fluid_basin_stir(
        self,
        obs: CausalSceneObservation,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        listener_anchor(obs, "liquid", "basin", "vessel", "cup")
        run = _basin_run(obs, _fluid_scales(obs))
        primary, auxiliary, drops, count = _tracks(self, run)
        source = signed_pressure((primary, auxiliary, drops))
        meta = _basin_meta(obs, run.s, count)
        meta["fluid_audit"] = _audit(run, primary, auxiliary, drops, source)
        out = project_source(source, obs, "liquid", "basin")
        spatial = current_listener() is not None
        discrete = self._mix_fluid_discrete_events(obs, out, spatial=spatial)
        if spatial:
            out += discrete
        return source_report(obs, out, meta)
