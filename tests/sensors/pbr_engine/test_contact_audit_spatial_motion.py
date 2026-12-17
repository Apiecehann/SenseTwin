import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.evidence_geometry import rigid_fields
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from metadata_fixtures import CASES, observation
from physical_fixtures import renderer

def _renewal_track():
    dx = 2.**-18
    coord = np.r_[np.arange(1, 2001), np.arange(1999, -1, -1)]*dx
    return coord, np.full(len(coord), dx*SR)


@pytest.mark.parametrize("count", [1., 600.], ids=["point", "wide-face"])
def test_spatial_renewal_retraces_travel(count):
    from sensetwin.sensors.audio.pbr_engine.distributed_contact import (
        spatial_renewal,
    )
    coord, speed = _renewal_track()
    force = spatial_renewal(coord, .0004, count, SR, speed, 4)
    np.testing.assert_array_equal(force[:2000], -force[2000:][::-1])
    np.testing.assert_array_equal(
        force[:291],
        spatial_renewal(coord[:291], .0004, count, SR, speed[:291], 4))


def test_spatial_renewal_duty_follows_contact_width():
    from sensetwin.sensors.audio.pbr_engine.distributed_contact import (
        spatial_renewal,
    )
    coord, speed = _renewal_track()
    point, face = [spatial_renewal(coord, .0004, count, SR, speed, 4)
                   for count in (1., 600.)]
    assert np.count_nonzero(point) < .03*len(point)
    assert np.count_nonzero(face) > .75*len(face)


def _seam_body():
    return dict(
        center_m=(1., 2., .1), rot_wxyz=(.5**.5, 0., 0., .5**.5),
        bound_parts=[
            dict(material=m, bounds_m=((-1., y, 0.), (1., y+.15, .02)))
            for m, y in (("wood", -.15), ("steel", 0.))])


def _seam_points():
    return np.array([[1.05, 2., .12], [.95, 2., .12]])


def test_seam_partition_follows_transformed_panel_edges():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        seam_fraction,
    )
    np.testing.assert_array_equal(seam_fraction(_seam_body(), {},
                                                _seam_points()), [0, 1])


def test_seam_partition_weights_measured_panel_load():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        seam_fraction,
    )
    channels = dict(wood_plate_load_n=np.array([1., 4.]),
                    metal_plate_load_n=np.array([3., 0.]))
    np.testing.assert_array_equal(
        seam_fraction(_seam_body(), channels, _seam_points()), [.75, 0.])


def _groove_scene():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        apply_scene_geometry,
    )
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    n = 2400
    obs = CausalSceneObservation(
        "planar_guided_slide", n/SR, n, 5, primary_material="hardwood",
        secondary_material="steel", load_n_48k=np.ones(n),
        slip_speed_48k=np.full(n, .12),
        rail_load_n_48k=np.r_[np.zeros(n//2), np.ones(n//2)])

    def part(dims, mat):
        return dict(prim=mat, dims_m=dims, material=mat, basis="config",
                    shape="solid_block")

    bodies = dict(block=part((.06, .06, .04), "hardwood"),
                  table=part((1.2, .8, .05), "wood_medium"),
                  guide_left=part((.012, .38, .018), "steel"))
    apply_scene_geometry(obs, bodies, {}, {"receiver": "steel"})
    return obs, n


def test_lateral_rail_adds_an_independent_slide_path(renderer, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.rigid import (
        finalize as render_finalize,
    )
    obs, n = _groove_scene()
    pairs = []
    compile_plan = render_finalize.compile_two_body_slide_plan

    def observe(mat_a, mat_b, a, b, *args, **kwargs):
        pairs.append((mat_b.name, sorted(b.dims_m)))
        return compile_plan(mat_a, mat_b, a, b, *args, **kwargs)

    monkeypatch.setattr(render_finalize, "compile_two_body_slide_plan",
                        observe)
    both = renderer.render_stream_window(obs)[0]
    floor = renderer.render_stream_window(
        replace(obs, rail_load_n_48k=np.empty(0)))[0]
    assert (("wood_medium", [.05, .8, 1.2]) in pairs
            and ("steel", [.012, .018, .38]) in pairs)
    np.testing.assert_array_equal(both[:n//2], floor[:n//2])
    assert np.linalg.norm(both-floor) > 0


def test_rail_and_floor_share_the_metered_budget(renderer, monkeypatch):
    obs, n = _groove_scene()
    allocations = []
    render_slide = renderer._principled_slide

    def capture(scene, plan, speed, watts, *args, **kwargs):
        allocations.append((scene.load_n_48k.copy(), watts.copy()))
        return render_slide(scene, plan, speed, watts, *args, **kwargs)

    monkeypatch.setattr(renderer, "_principled_slide", capture)
    meter = np.full(n, .006)
    metered = renderer.render_stream_window(replace(obs, power_w_48k=meter))[0]
    assert len(allocations) == 2
    np.testing.assert_array_equal(allocations[0][0], obs.load_n_48k)
    assert np.any(allocations[1][1][n//2:] > 0)
    assert np.all(allocations[0][1]+allocations[1][1] <= meter+1.e-12)
    cost = (4*math.pi*(metered.astype(float)/GLOBAL_MIC_GAIN)**2
            / AIR_IMPEDANCE)
    assert np.max(np.cumsum(cost-meter)) <= 1.e-9


def _orbit_geometry():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
        apply_scene_geometry,
    )
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    obs = CausalSceneObservation("solid_sphere_roll_collide", .1, 4800, 5,
                                 bowl_curvature_m=.18)
    ball = dict(prim="specimen", shape="solid_sphere", dims_m=(.04,)*3,
                mass_kg=.02, material="wood_medium")
    shell = dict(prim="support", shape="solid_block", dims_m=(.24, .24, .055),
                 mass_kg=.24, material="hardwood", kinematic=True)
    apply_scene_geometry(obs, {"specimen": ball, "support": shell}, {}, {})
    return obs


def test_orbit_uses_the_loaded_shell_shape():
    a, b, _ = PBRPhysicalRenderer._contact_geometry(_orbit_geometry())
    rim, depth, _ = b.dims_m
    assert b.shape == "thin_bowl_shell" and rim == pytest.approx(
        math.sqrt(depth*(.36-depth)))
    assert (rim**2+depth**2)/(2*depth) == pytest.approx(.18)
    assert b.curvature_m == pytest.approx(.18)


def test_orbit_normal_port_stays_bounded():
    a, b, _ = PBRPhysicalRenderer._contact_geometry(_orbit_geometry())
    p = compile_two_body_slide_plan(material(a.material),
                                    material(b.material), a, b, .3,
                                    rolling=True)
    assert "shell" in p.receiver.labels
    assert 0 < p.normal_pressure_per_sqrt_w**2 < AIR_IMPEDANCE/(2*math.pi)


def _drawer_run():
    from sensetwin.sensors.audio.pbr_engine.extraction.kinematics import (
        _drawer_stops,
    )
    t = np.arange(12)*.02
    vel = np.array([0., .08, .08, .04, .002, 0., .09, .09, .045, .003, 0., 0.])
    pos = np.array([.04, .044, .047, .048, .049, .05, .09, .095, .099, .0999,
                    .1, .1])
    return _drawer_stops, t, vel, pos


def test_drawer_stop_records_the_limit_approach_speed():
    stops, t, vel, pos = _drawer_run()
    event, = stops(t, vel, .35, (0., .1), pos)
    assert event.v_impact_m_s == .003
    assert event.energy_j == pytest.approx(.5*.35*.003**2)
    positions = np.array([.01, .04, .075, .099, .1])
    gentle, = stops(t[:5], np.array([1., 1., .05, .002, 0.]), 1., (0., .1),
                    positions)
    slam, = stops(t[:5], np.array([1., 1., 1., 1., 0.]), 1., (0., .1),
                  positions)
    assert slam.energy_j == .5
    assert gentle.energy_j == pytest.approx(.5*.002**2)


def test_drawer_hold_before_the_limit_is_ignored():
    stops, t, vel, pos = _drawer_run()
    events = stops(t, vel, .35, (0., .1), pos)
    assert len(events) == 1
    event, = events
    assert event.time_s == t[10]


def test_hinge_leaf_uses_its_bound_mesh():
    from sensetwin.sensors.audio.pbr_engine.evidence_geometry import apply_scene_geometry
    from sensetwin.sensors.audio.pbr_engine.core.observation import (
        CausalSceneObservation,
    )
    leaf = dict(name="Transparent_side_opening_door",material="clear_acrylic",dims_m=(.204,.003,.18),shape="flat_plate")
    static_leaf = dict(leaf, dims_m=(.5,.01,.45), on_hinge_link=False)
    hinge = dict(prim="hinge", dims_m=(.433,.469,.412), mass_kg=2., shape="solid_block",
                 bound_parts=(static_leaf, dict(leaf, on_hinge_link=True)))
    obs = CausalSceneObservation("joint_lugre_and_seal", .1, 4800, 3, joint_submode="hinge",
                                 primary_material="lubricated_hinge_bearing")
    apply_scene_geometry(obs, {"hinge":hinge,
                               "support":dict(prim="Support",
                                              shape="solid_block")}, {}, {})
    assert obs.primary_shape=="flat_plate" and obs.specimen_dims_m==(.204,.18,.003)
    assert material(obs.primary_material)==material("acrylic")
    assert obs.mass_kg==pytest.approx(.204*.18*.003*material("acrylic").density_kg_m3)
