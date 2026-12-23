"""Reciprocal interpolation, mass weighting and pressure reaction."""

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE as Z,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.air_coupling import (
    Sheets, _Fluid,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirGrid, SharedAir,
)


def test_moving_sheet_power_identity():
    axes = ([0., .2, .7, 1.], [0., .13, 1.], [0., 1.])
    air = SharedAir(AirGrid(axes))
    xyz = np.array([[.33, .54, .65], [.5, .6, .8]])
    normals = np.array([[.6, 0., .8], [0., 0., -1.]])
    sheets = Sheets(xyz, normals, np.ones(2), np.eye(2), np.zeros(2))

    def field(x, y, z):
        return Z * np.stack((x+y, z+y, x-y, x*z), axis=-1)

    state = air.initial(field)
    fluid = _Fluid(state, sheets)
    impulse = np.array([.0002, -.0001])
    advanced = fluid.push(impulse)
    velocity = air.observe(state, xyz)[1]
    before = np.sum(velocity * normals, axis=1)
    after = np.sum(air.observe(advanced, xyz)[1] * normals, axis=1)
    np.testing.assert_allclose(before, fluid.speed)
    np.testing.assert_allclose(after-before, fluid.mobility @ impulse)
    np.testing.assert_allclose(advanced.energy_j - state.energy_j,
                               impulse @ (before+after)/2, atol=1e-14)
    assert np.linalg.eigvalsh(fluid.mobility).min() > 0
    assert not advanced.field.flags.writeable
