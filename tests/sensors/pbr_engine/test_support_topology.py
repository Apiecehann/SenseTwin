"""Feature extraction respects mesh connectivity and bearing evidence."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.support_topology import (
    bearing_port, mesh_candidates,
)


def _bearing(candidates, position):
    return bearing_port(candidates, position, (0, 0, 1), (.001, .99), "p")


def test_disconnected_finite_lines_and_subdivision():
    xyz = [(x, 0, 0) for x in (-2, -1.5, -1, 1, 2)] + [(0, 0, 1)]
    split = mesh_candidates(xyz, [(0, 1, 5), (1, 2, 5), (3, 4, 5)])
    whole = mesh_candidates(xyz, [(5, 2, 0), (5, 4, 3)])
    assert split == whole
    assert [c.port.kind for c in split] == ["line", "line"]
    assert split[0].port.length_m == 1
    _bearing(split, (-1.2, 0, 0))
    with pytest.raises(ValueError, match="got 0"):
        _bearing(split, (0, 0, 0))


def test_point_or_surface_and_annotation():
    xyz = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 1, 2), (0, 1, 3)]
    tip, = mesh_candidates(xyz, faces, side=1)
    assert tip.port.kind == "point"
    with pytest.raises(ValueError, match="area"):
        mesh_candidates(xyz, faces)
    with pytest.raises(ValueError, match="subset"):
        mesh_candidates(xyz, faces, edges=[(0, 3)])
    pair = mesh_candidates(xyz, faces, edges=[(0, 1), (0, 2)])
    with pytest.raises(ValueError, match="got 2"):
        _bearing(pair, (0, 0, 0))
    edge = mesh_candidates(xyz, faces, edges=[(1, 0)])
    assert _bearing(edge, (0, 0, 0)).kind == "point"


def test_rim_follows_chords_including_split_edges():
    angles = np.arange(8) * np.pi / 4
    rim = np.c_[np.cos(angles), np.sin(angles), np.zeros(8)]
    mid = (rim[0] + rim[1]) / 2
    xyz = np.vstack((rim, mid, (0, 0, 1)))
    faces = [(i, (i + 1) % 8, 9) for i in range(1, 8)]
    a, = mesh_candidates(xyz, faces + [(0, 1, 9)])
    b, = mesh_candidates(xyz, faces + [(0, 8, 9), (8, 1, 9)])
    assert a.port.position == pytest.approx(b.port.position)
    assert a.port.samples == b.port.samples == 8
    assert a.port.radius_m == pytest.approx(b.port.radius_m)
    assert a.port.kind == "ring"
    assert a.port.radius_m == pytest.approx(1)
    assert _bearing((a,), mid).radius_m is None
    with pytest.raises(ValueError, match="got 0"):
        _bearing((a,), mid / np.linalg.norm(mid))
