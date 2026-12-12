"""Public funding regressions for zero-power friction excursions."""
from dataclasses import replace

import numpy as np
import pytest

from test_friction_render import _observation, _prepare, _renderer, _source
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source_active,
)
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    source_key,
)


def _power_source(power):
    values = np.asarray(power, dtype=np.float64)
    count = len(values)
    return replace(
        _source(), n_samples=count,
        sample_times_s=np.arange(count, dtype=np.float64) * 0.02,
        end_s=0.06,
        normal=np.tile([0.0, 0.0, 1.0], (count, 1)),
        normal_load_n=np.full(count, 10.0),
        slip_speed_m_s=np.ones(count),
        power_w=values,
        tangential_force_world_n=np.tile([3.0, 0.0, 0.0], (count, 1)),
        position_world_m=np.zeros((count, 3)),
    )


@pytest.mark.parametrize("power", ([0.0, 10.0, 10.0],
                                  [10.0, 10.0, 0.0]))
def test_prepare_zero_power_traction_is_unfunded(native_lib, power):
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((_power_source(power),)))
    item = prepared.sources[0]

    assert item.start == 0
    assert item.scale == 0.0
    assert np.any(item.source.power_w == 0.0)
    assert np.all(np.linalg.norm(
        item.source.tangential_force_world_n, axis=1) == 3.0)
    assert all(not np.any(bank.drive) for bank in item.banks)
    audio, _meta = render_prepared_raw(renderer, prepared, False)
    np.testing.assert_array_equal(audio, np.zeros(len(audio)))
    details = prepared.meta["source_energy"][source_key(item)]
    assert details["scale"] == 0.0


def test_prepare_normally_funded_source_is_unchanged(native_lib):
    renderer = _renderer(native_lib)
    prepared = _prepare(
        renderer, _observation((_power_source([10.0, 10.0, 10.0]),)))
    item = prepared.sources[0]

    assert item.start == 0
    assert item.scale == 1.0
    assert item.source.n_samples == int(0.06 * SR)
    np.testing.assert_array_equal(
        item.source.power_w, np.full(int(0.06 * SR), 10.0))
    assert all(np.any(bank.drive) for bank in item.banks)
    audio, _meta = render_prepared_raw(renderer, prepared, False)
    assert np.any(audio != 0.0)


def test_active_resampling_uses_signed_traction_for_span():
    source = replace(
        _power_source([0.0, 10.0, 10.0]),
        tangential_force_world_n=None,
        signed_traction_n=np.tile([3.0, 0.0, 0.0], (3, 1)),
    )
    sampled, start = resample_friction_source_active(source, 4800)

    assert start == 0
    assert sampled.n_samples == int(0.06 * SR)
    assert sampled.power_w[0] == 0.0
    assert sampled.signed_traction_n[0, 0] == 3.0
