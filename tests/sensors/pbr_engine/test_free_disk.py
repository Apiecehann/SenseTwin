"""Free-edge circular Kirchhoff modes and measured impact work."""

import numpy as np
import pytest
from scipy.special import ivp, jvp
from types import SimpleNamespace

from sensetwin.sensors.audio.pbr_engine.physics import radiation_warp
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, JunctionSpec, compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_plate import (
    build_plate,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.free_disk import (
    free_modes,
)
from sensetwin.sensors.audio.pbr_engine.render import point_wrench as wrench
from test_disk_traction import H, R, _disk, _matrix


def test_thin_limit():
    # Arch. Mech. 66 (2014), p.401 Table 3, h/R = .001.
    modes = free_modes(.3, 14)
    values = [mode.k ** 2 for mode in modes if not mode.sine]
    expected = [5.358, 9.003, 12.439, 20.474, 21.835, 33.495, 35.260,
                38.443]
    np.testing.assert_allclose(values, expected, rtol=0, atol=.001)
    assert free_modes(.3, 12) == modes[:11]


@pytest.mark.parametrize("nu", [0., .3, .33, .49])
def test_free_edge_derivatives(nu):
    for mode in free_modes(nu, 32):
        k, n = mode.k, mode.order
        u, v, w, t = [
            k ** d * (jvp(n, k, d) + mode.mixture * ivp(n, k, d))
            for d in range(4)]
        moment = w + nu * (v - n ** 2 * u)
        shear = t + w - v - n ** 2 * (v - 2 * u)
        shear -= (1 - nu) * n ** 2 * (v - u)
        assert abs(moment) < 1e-9
        assert abs(shear) < 1e-8


def test_surface_orthogonality_and_uniform_load():
    model = build_plate(_disk(boundary="free", max_modes=24))
    assert np.count_nonzero(np.diag(model.K) == 0) == 6
    assert not model.port_maps["area"][1:].any()
    surface = model.aperture.modal
    xy = surface.points[:, :2] / R
    fields = [np.ones(len(xy)), 2 * xy[:, 0], 2 * xy[:, 1]]
    fields.extend(surface.shape(i, surface.points)
                  for i in range(len(surface.rows)))
    basis = np.asarray(fields)
    gram = (basis * surface.weights) @ basis.T / (np.pi * R ** 2)
    np.testing.assert_allclose(gram, np.eye(len(fields)), atol=1e-11)
    assert not model.port_maps["centre"][6:8].any()
    assert model.port_maps["rim"][6, 0] != 0


def test_unreduced_angular_pickup_includes_yaw():
    disk = _disk(boundary="free")
    model = build_plate(disk)
    source = SimpleNamespace(blocks=(np.eye(len(model.M)),))
    bank = SimpleNamespace(radiation_source=source)
    metadata = model.modal_inertia, None
    angular = wrench._angular_rows(bank, disk, 0, metadata)
    moment = np.cross([R, 0., 0.], np.eye(3)).T
    delta = _matrix(model, "rim") - _matrix(model, "centre")
    np.testing.assert_allclose(angular[:6] @ moment, delta[:6], atol=1e-12)


def test_measured_drive_and_energy(monkeypatch):
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    disk = _disk(boundary="free")
    spring = JunctionSpec("s", "support", ("disk.rim",),
                          stiffness_n_m=1e5, damping_ns_m=1.)
    scene = AssemblySpec((disk,), (spring,), contact_ports=("disk.centre",))
    bank = compile_assembly(scene)
    model = build_plate(disk)
    rows, = bank.radiation_source.blocks
    base, sample = wrench._resolve(bank, "disk.centre", None)
    impulse = np.array([.1, -.3, .9])
    for name in ("x", "y", "rim"):
        point = next(p.position for p in disk.ports if p.id == name)
        located = wrench._located(base, sample, point)
        projected = wrench.point_pickup(point, *located)
        direct = rows.T @ _matrix(model, name)
        np.testing.assert_allclose(projected, direct, atol=1e-12)
        speed = projected @ impulse
        work = impulse @ (direct.T @ speed) / 2
        assert work == pytest.approx(speed @ speed / 2)
    with pytest.raises(ValueError, match="outside radius"):
        wrench._located(base, sample, (1.01 * R, 0, H / 2))
