"""Prescribed load evidence stays independent of generated excitation."""
import numpy as np
import pytest

from test_friction_source import _source
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord, ContactRecordError,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_work import (
    ContactPointEvent,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSourceError,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source_active,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.core.point_binding import Binding


@pytest.mark.parametrize("summary", [
    (1.,), (1., .01), (1., .01, 100., 100.), (None, None, None),
])
def test_invalid_summary_cannot_change_strike_origin(summary):
    with pytest.raises(ContactRecordError):
        ContactRecord.measured(0., summary)


@pytest.mark.parametrize("summary", [None, (), (0., .01, 0.)])
def test_strike_origin_is_independent_of_event_energy_and_holds(summary):
    hold = ContactRecord.sustained(.01, .02, 3.)
    record = ContactRecord.measured(0., summary, (hold,))
    event = DiscreteStrikeEvent(0., 1., contact=record)
    assert event.measured_load == (summary or None)
    assert event.load_intervals == ((.01, .02, 3., 0.),)


def test_zero_power_traction_survives_alongside_angular_excitation():
    angular = np.array([0., 1., 0.])
    source = _source(
        power_w=angular, spin_power_w=angular, rolling_power_w=np.zeros(3),
        rolling_speed_rad_s=np.zeros(3), spin_speed_rad_s=angular,
    )
    active, start = resample_friction_source_active(source, 3, sr=100)
    assert start == 0
    np.testing.assert_array_equal(active.spin_power_w, angular)
    np.testing.assert_array_equal(
        active.tangential_force_world_n, source.tangential_force_world_n)


@pytest.mark.parametrize("vector", [None, np.zeros((3, 3))])
def test_traction_requires_exactly_one_representation(vector):
    with pytest.raises(ContinuousFrictionSourceError, match="exactly one"):
        _source(tangential_force_world_n=vector, signed_traction_n=vector)


def test_automatic_and_isolated_point_inputs_cannot_drive_twice():
    source = _source()
    event = ContactPointEvent(
        source.source_id, source.segment_id, 0, (1, 2), 0., {})
    with pytest.raises(ValueError, match="automatic and isolated"):
        CausalSceneObservation(
            "slide", .03, 1440, 1, friction_sources=(source,), contact_mu=.4,
            contact_points=event, point_bindings=(Binding(0, 0, (), (), ()),))
