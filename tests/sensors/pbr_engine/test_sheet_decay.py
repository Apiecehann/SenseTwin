"""Released sheet packets fund both active pressure and free decay."""
from dataclasses import replace
from math import pi, sqrt
from unittest.mock import patch

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels import avalanche
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material

from physical_fixtures import renderer
from public_gate_material_contacts import (
    CONTINUUM_CASES, CONTINUUM_IDS, _continuum_observation,
)


def _efficiency(obs):
    mat = resolve_si_material(obs.primary_material)
    width, length, gauge = obs.specimen_dims_m
    stiffness = mat.youngs_pa / (1 - mat.poisson**2)
    if obs.soft_submode == "paper_tear":
        # Bend energy density at the crease strain of 0.023.
        bend = stiffness * gauge * .023**2 / 6
        return bend / (bend + mat.fracture_energy_j_m2)
    area = width * length
    speed = sqrt(stiffness / mat.density_kg_m3)
    omega = 1 / (area / (pi**2 * speed * gauge) + sqrt(area) / C_AIR)
    ka = omega * sqrt(area / pi) / C_AIR
    radiation = AIR_IMPEDANCE * area * ka**2 / (4 * (1 + ka**2))
    mass = mat.density_kg_m3 * area * gauge / 4
    return radiation / (radiation + omega * mass * mat.loss_factor_eta)


def _support_end(drive, pulse):
    # The orthogonal phase can extend the impulse by one delayed sample.
    arrivals = np.flatnonzero(drive)
    return arrivals[-1] + len(pulse) + 1 if len(arrivals) else 0


def _check_energy(obs, streams, pressure, stop):
    work = obs.power_w_48k / SR
    for event in obs.events:
        work[round(event.time_s * SR)] += event.energy_j
    packets = sum(drive**2 for drive, _ in streams)
    assert not work[stop:].any()
    assert not packets[stop:].any()
    assert np.all(np.cumsum(packets) <= np.cumsum(work))

    joules = np.square(pressure, dtype=float) * 4 * pi / (AIR_IMPEDANCE * SR)
    released = _efficiency(obs) * np.cumsum(packets)
    # Pressure is rounded to float32 before squaring.
    tolerance = 2 * float(np.finfo(np.float32).eps)
    assert np.all(np.cumsum(joules) <= released * (1 + tolerance))
    departed = joules[:stop].sum()
    pending = joules[stop:].sum()
    assert pending > 0
    assert departed + pending == pytest.approx(
        released[stop - 1], rel=tolerance, abs=0.)


@pytest.mark.parametrize("name", [
    "paper-tear", "paper-tear-snaps", "adhesive-peel",
])
def test_sheet_discharges_only_pending_packets(renderer, name):
    case = CONTINUUM_CASES[CONTINUUM_IDS.index(name)]
    obs = _continuum_observation(case)
    start, last = np.flatnonzero(obs.power_w_48k)[[0, -1]]
    stop = int(last + 1)
    with patch.object(avalanche, "compact_wave",
                      wraps=avalanche.compact_wave) as emit:
        pressure, meta = renderer.render_stream_window(obs)
    emit.assert_called_once()
    streams = emit.call_args.args
    end = max(_support_end(*stream) for stream in streams)
    assert stop < end < len(pressure)
    assert not pressure[:start].any()
    assert not pressure[end:].any()
    _check_energy(obs, streams, pressure, stop)

    short = replace(obs, duration_s=stop / SR, n_samples=stop,
                    power_w_48k=obs.power_w_48k[:stop])
    prefix, early = renderer.render_stream_window(short)
    assert early["micro_snaps"] == meta["micro_snaps"]
    np.testing.assert_array_equal(prefix, pressure[:stop])
