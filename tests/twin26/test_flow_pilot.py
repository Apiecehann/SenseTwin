"""Unit fixtures check the A01 clocks and mass balance, separately from recorded pilots."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal.jet_data import flow_observations


def example():
    pcm = np.arange(22 * 1600, dtype="<i2")
    sent = np.array([1.0, 1.0, 1.0, 1.0])
    received = np.array([0.0, 0.0, 0.0, 1.0])
    total = 2 + received
    slope = (0.0388 - 0.0413) / 0.091
    height = (np.cbrt(0.0413**3 + 3 * slope * total * 1e-6 / np.pi) - 0.0413) / slope
    parcels = []
    for i in range(3):
        age = (i + 1) / 30
        length = (1 + 9.81 * age) / 240
        radius = np.sqrt(1e-6 / (np.pi * length))
        parcels.append([i, 0.0, 1.0, 1.0, 0.0, 0.0, 0.157 - age - 4.905 * age**2, length, radius])
    return dict(
        levels=np.c_[sent, received, total, height],
        parcels=np.array(parcels),
        pcm=pcm,
        packets=pcm[: 3 * 1600].copy().reshape(3, 1600),
        decisions=np.array([[False, False], [True, False], [True, True]]),
        sent_ml=sent,
        received_ml=received,
        outlet_ml_s=[30.0, 0.0, 0.0, 0.0],
        arrival_ml_s=[0.0, 0.0, 0.0, 30.0],
    )


def test_only_decisions_are_exposed_and_tail_is_retained():
    a = example()
    t, state, action, flow = flow_observations(a)
    np.testing.assert_array_equal(t, np.arange(1, 4) / 30)
    np.testing.assert_array_equal(action, a["decisions"])
    assert state.shape == (3, 4) and flow.shape == (3, 2)
    assert not state[:, 1].any() and not flow[:, 1].any()
    assert len(a["pcm"]) == 22 * 1600 and a["levels"][-1, 1] == 1


@pytest.mark.parametrize(
    "key,index",
    [
        ("packets", (1, 17)),
        ("decisions", (0, 1)),
        ("levels", (1, 3)),
        ("parcels", (2, 0)),
        ("parcels", (0, 6)),
        ("parcels", (1, 8)),
        ("outlet_ml_s", 2),
    ],
)
def test_wrong_packet_stop_volume_or_parcel_fails(key, index):
    a = example()
    a[key][index] = 1 + a[key][index]
    with pytest.raises(ValueError):
        flow_observations(a)
