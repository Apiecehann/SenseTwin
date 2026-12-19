"""A04 collider identity, solver clock and port coordinates."""

from types import SimpleNamespace as NS

import numpy as np
from newton import GeoType
import pytest

from sensetwin.envs.sim2real_bench import audio_archive as archive
from sensetwin.envs.sim2real_bench.audio_ports import (
    collider_inputs, contacts, surfaces,
)
from tests.envs.test_benchmark_audio_archive import _batches


def _header():
    model = NS(
        shape_type=[GeoType.BOX, GeoType.CYLINDER, GeoType.BOX],
        shape_scale=[(.017, .008, .00023), (.0875, .0025, 0),
                     (.017, .008, .00023)],
        shape_transform=[(.127, -.024, -.04577, 0, 0, 0, 1),
                         (0, 0, .0025, 0, 0, 0, 1),
                         (.127, .024, -.04577, 0, 0, 0, 1)])
    specs = {"blade_plate": ([0, 2], [1])}
    observer = NS(model=model, specs=specs)
    return dict(task="aud_04_spatula_scrape", specs=specs,
                observer_model=dict(shape_body=[4, 2, 4]),
                colliders=collider_inputs(observer))


def _binding():
    owner = NS(source_id="blade_plate")
    points = (NS(world=0, owner=owner, shapes=(0, 1), bodies=(4, 2),
                 ordinal=0),
              NS(world=0, owner=owner, shapes=(1, 2), bodies=(2, 4),
                 ordinal=1))
    data = dict(pose_body=[2, 4], body_pose_pre=[
        [(0, 0, 0, 0, 0, 0, 1), (.127, 0, .051, 0, 0, 1, 0)]],
        point_world_m=[(0, .024, .005), (0, -.024, .005)],
        force_on_body0_world_n=np.array([[0, 0, 1], [0, 0, 0]]),
        torque_on_body0_contact_nm=np.array([[0, 0, 0], [0, 0, 1]]))
    return NS(clock=[NS(substep_index=0, points=points)],
              contact_points=lambda: data)


def test_reversed_pair_and_two_tines_share_one_spatula():
    right, left = contacts(_header(), _binding())
    a, floor = right.ports
    b = left.ports[1]
    assert a.owner == b.owner == (0, 4)
    assert floor.owner == left.ports[0].owner == (0, 2)
    assert a.surface.name == "right_tine"
    assert b.surface.name == "left_tine"
    assert a.point_shape_m == pytest.approx((0, 0, -.00023))
    assert b.point_shape_m == pytest.approx(a.point_shape_m)
    assert floor.point_shape_m == pytest.approx((0, .024, .0025))


def test_wrong_geometry_or_ownership_rejected():
    header = _header()
    header["observer_model"]["shape_body"][2] = 5
    with pytest.raises(ValueError, match="ownership"):
        surfaces(header)
    header["colliders"][1]["scale"][0] = .09
    with pytest.raises(ValueError, match="geometry"):
        surfaces(header)


def test_no_pose_fallback():
    binding = _binding()
    del binding.contact_points()["body_pose_pre"]
    with pytest.raises(ValueError, match="step poses"):
        tuple(contacts(_header(), binding))


def test_loaded_unknown_collider_rejected():
    binding = _binding()
    binding.clock[0].points[0].shapes = (3, 1)
    with pytest.raises(ValueError, match="unsupported"):
        tuple(contacts(_header(), binding))
    binding.contact_points()["force_on_body0_world_n"].fill(0)
    assert len(tuple(contacts(_header(), binding))) == 1


@pytest.mark.parametrize("offset", [0, -1])
def test_local_drain_and_absolute_solver_clock(tmp_path, monkeypatch, offset):
    bind = archive._bind_sequence

    def verified(forces, batch, previous, index, count):
        points = forces.contact_points
        sequence = index * count + count // 2 + 1
        points["solve_sequence"] = np.array(
            [sequence, sequence + offset], dtype=np.int32)
        points["solver_row"] = np.arange(2, dtype=np.int32)
        return bind(forces, batch, previous, index, count)

    monkeypatch.setattr(archive, "_bind_sequence", verified)
    if offset:
        with pytest.raises(ValueError, match="mixed solve sequences"):
            _batches(tmp_path, monkeypatch)
        return
    _, batches = _batches(tmp_path, monkeypatch)
    assert [b.capture_sequence for b in batches] == [4, 8, 12]
    assert batches[1].contact_points["solve_sequence"].tolist() == [7, 7]
