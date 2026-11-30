"""Placement requires real support, a prior lift and an unloaded distant hand."""

from collections import Counter
import math

import numpy as np
import pytest

from tasks.audio_physical.place import EVIDENCE_FIELDS, PlaceCfg, PlaceTask, released_placement
from tasks.audio_physical.place_geometry import cube_mesh, disc_mesh, CUBE_DENSITY, DISC_DENSITY
from tasks.audio_physical.tap_geometry import mass_properties


@pytest.mark.parametrize("change", [
    {"lifted": 0}, {"tool_distance_m": 0.03}, {"max_jaw_force_n": 0.3},
    {"plate_speed_m_s": 0.02}, {"cube_angular_speed_rad_s": 0.2},
    {"plate_upright": 0.95}, {"pair_load_n": 0.0},
    {"plate_height_error_m": 0.008}, {"plate_angular_speed_rad_s": 0.2},
    {"pair_load_n": float("nan")},
    {"pair_load_n": float("inf")},
])
def test_release_support_and_settling_are_all_required(change):
    values = dict(zip(EVIDENCE_FIELDS, (1, 0.15, 0.0, 0.0, 0.0, 1.0, 1.4, 0.0, 0.0)))
    assert released_placement(**values)
    assert not released_placement(**(values | change))


@pytest.mark.parametrize("builder,density,size,upper_mass", [
    (cube_mesh, CUBE_DENSITY, (0.06, 0.06, 0.06), 650 * 0.06 ** 3),
    (disc_mesh, DISC_DENSITY, (0.1188, 0.1188, 0.008), 2500 * math.pi * 0.0594 ** 2 * 0.008),
])
def test_closed_geometry_matches_nominal_size_and_mass(builder, density, size, upper_mass):
    points, faces = builder()
    assert np.allclose(np.ptp(points, axis=0), size)
    edges = Counter(tuple(sorted((a, b))) for face in faces
                    for a, b in zip(face, np.roll(face, 1)))
    assert set(edges.values()) == {2}
    mass, centre, inertia = mass_properties(points, faces, density)
    assert 0.98 * upper_mass < mass < upper_mass
    assert np.allclose(centre, 0, atol=1e-12)
    assert np.linalg.eigvalsh(inertia).min() > 0


def test_variant_declares_recorded_evidence_without_changing_cube_plate():
    from tasks.cube_plate.cfg import CubePlateCfg

    base = CubePlateCfg()
    cfg = PlaceCfg()
    task = PlaceTask(cfg)
    assert task.spec.task_id == "OSL-AudioPlace-Warp-v0"
    privileged = next(g for g in task.spec.observations.groups if g.name == "privileged")
    assert privileged.dim == 25
    assert privileged.terms[-1] == "placement_evidence"
    assert task.spec.metadata["state_fields"]["pair_load_n"] == [22, 23]
    assert cfg.placement_params["inside_radius"] == pytest.approx(
        base.terminations.success.params["inside_radius"] - 0.0005)
    assert task.spec.success.goal_region == (cfg.placement_params["inside_radius"],)
    assert task.metrics()["Task/threshold_inside_radius"] == cfg.placement_params["inside_radius"]
    assert task.spec.metadata["physical_geometry"]["cube_mass_kg"] < 0.141
    assert cfg.placement_params["hold_steps"] == 30
    assert base.terminations.success.func.__name__ == "place_on_plate"
    assert type(base.scene.cube.spawn) != type(cfg.scene.cube.spawn)


def test_catalogue_selects_the_refined_registered_variant():
    from tasks.audio_physical.catalog import TASKS
    from tasks.registry import registration

    assert TASKS["place"].selector_args == ("--task", "OSL-AudioPlace-Warp-v0")
    assert TASKS["place"].controller == "scripted"
    assert registration(TASKS["place"].task_id).cfg_entry == "tasks.audio_physical.place:PlaceCfg"
