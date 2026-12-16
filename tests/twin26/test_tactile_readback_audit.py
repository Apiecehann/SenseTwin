"""Optical coverage is measured separately for each pad and for each decision."""

import numpy as np
import pytest
from scripts.verify_twin26_tactile import pad_stats


def test_off_face_force_is_not_an_optical_response():
    r = pad_stats(np.array([4, 2, 3, 0]), np.array([0, 2, 1, 0]), np.array([False, True, True, False]))
    assert r["contact_frames"] == 3
    assert r["loaded_frames"] == r["response_frames"] == 2
    assert r["only_outside_frames"] == 1
    assert r["outside_frames"] == 2
    assert r["excluded_load_fraction"] == pytest.approx(6 / 9)


def test_unresponsive_under_load_records_frames_and_peak():
    r = pad_stats(np.array([1, 0.002, 2]), np.array([1, 0.002, 2]), np.array([True, False, True]))
    assert r["unchanged_under_load"] == [1]
    assert r["unchanged_peak_N"] == 0.002


def test_unloaded_pad_has_no_force_denominator():
    r = pad_stats(np.zeros(4), np.zeros(4), np.zeros(4, bool))
    assert r["excluded_load_fraction"] is None and r["contact_frames"] == 0


@pytest.mark.parametrize(
    "total,in_face,changed", [(1, 2, True), (1, 0, True), (np.nan, 1, True), (1, -1, False)]
)
def test_reject_phantom_contacts_and_invalid_load(total, in_face, changed):
    with pytest.raises(ValueError):
        pad_stats(np.array([total]), np.array([in_face]), np.array([changed]))
