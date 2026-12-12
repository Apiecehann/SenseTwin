"""Each contact member contributes traction in its own frozen pose frame."""
from dataclasses import replace

import numpy as np

from test_friction_render import (
    _compiled, _prepare, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    _group_map,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObject
from sensetwin.sensors.audio.pbr_engine.physics.group.namespace import (
    merge, namespaced,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_plan import (
    standalone_friction_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_impacts import (
    prepare_friction_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    _bind_impact_exports,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_geometry import (
    frozen_traction_force,
)
from test_friction_render import SPEC


def test_same_group_rotates_each_members_traction_independently(native_lib):
    spec = merge((namespaced("A", SPEC), namespaced("B", SPEC)))
    compiled = replace(
        _compiled("A", [[0., 1., 0.]], spec=spec, count=2),
        port_vectors={"A.plate.p0": np.array([[0., 1., 0.]]),
                      "B.plate.p0": np.array([[0., 2., 0.]])},
        port_vector_frames=dict.fromkeys(("A.plate.p0", "B.plate.p0"),
                                         np.eye(3)[[1, 2, 0]]),
    )
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        CompiledGroup, Group, GroupDiagnostics, GroupObject,
    )
    members = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    group = Group("AB", members)
    item = CompiledGroup(group, compiled, np.zeros((0, 1)))
    diagnostics = GroupDiagnostics(1, 0, 0, (), ())
    from sensetwin.sensors.audio.pbr_engine.physics.group.plan import (
        CompiledGroupPlan,
    )
    plan = CompiledGroupPlan((item,), (), (), diagnostics)
    root = 2 ** -0.5
    fixed = np.array([[0., 0., 0., 0., 0., 0., 1.]] * 2)
    rotated = np.array([[0., 0., 0., 0., 0., 0., 1.],
                        [0., 0., 0., 0., 0., root, root]])
    source = replace(
        _source(local=True), member_a_poses_xyzw=rotated,
        member_b_poses_xyzw=fixed,
        tangential_force_world_n=np.array([[1., 0., 0.]] * 2),
    )
    prepared = _prepare(_renderer(native_lib), _observation(source), plan)
    drive = prepared.sources[0].banks[0].drive
    rows_a = _group_map(compiled, "A.plate.p0")
    rows_b = _group_map(compiled, "B.plate.p0")
    sampled = prepared.sources[0].source
    force_a = frozen_traction_force(sampled, "member_a")
    force_b = frozen_traction_force(sampled, "member_b")
    expected = -rows_a @ force_a.T + rows_b @ force_b.T
    legacy = (rows_b - rows_a) @ force_b.T
    np.testing.assert_allclose(drive, expected, atol=1.0e-15)
    assert not np.allclose(drive, legacy, atol=1.0e-15)


def _observation(source):
    from test_friction_render import _observation as observation
    return observation((source,))


def test_standalone_pair_plan_uses_one_normal_vector():
    from test_friction_render import N, _observation as observation
    source = resample_friction_source(_source(), N)
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    obs = replace(observation((source,)), group_objects=objects,
                  group_auto_measured=True)
    plan = standalone_friction_plan(obs, source, objects)
    assert plan.groups


def test_measured_impact_uses_isolated_event_pose_graph(native_lib):
    from test_friction_render import _observation as observation
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    normal = np.array([0.002, 0.0, 1.0])
    normal /= np.linalg.norm(normal)
    contact = ContactRecord(
        0.0, "A.plate.p0", "B.plate.p0", tuple(normal),
        impulse_ns=0.01, duration_s=0.01, peak_force_n=1.0,
        source="automatic")
    event = DiscreteStrikeEvent(0.0, 0.001, contact=contact)
    obs = replace(
        observation(()), group_objects=objects, group_auto_measured=True,
        group_object_frames=(GroupObjectFrame(0.0, objects),),
        events=(event,))
    _bind_impact_exports(native_lib)
    impacts = prepare_friction_impacts(_renderer(native_lib), obs)
    assert len(impacts) == 1
    assert impacts[0].plan.validate_geometry is False
