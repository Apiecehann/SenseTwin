"""Contact traction stays in the frozen graph's assembly/group frame."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_friction_render import (
    SR, _compiled, _prepare, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    _group_map,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.graph import compile_assembly
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_profile import (
    PlateProfile,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    BoundaryLoad, GroupObject,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.namespace import (
    merge, namespaced,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_plan import (
    standalone_friction_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_source_plan import (
    source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_impacts import (
    prepare_friction_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_geometry import (
    frozen_traction_force,
)
from test_friction_render import SPEC
import group_cases as cases


def test_same_group_keeps_member_traction_in_group_frame(native_lib):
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
    np.testing.assert_allclose(force_a[:2], source.tangential_force_world_n)
    np.testing.assert_allclose(force_b[:2], source.tangential_force_world_n)
    np.testing.assert_allclose(drive, expected, atol=1.0e-15)


def test_posed_namespaced_group_normal_uses_one_traction_frame(native_lib):
    quat = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    fixed = np.array([[0., 0., 0., 0., 0., 0., 1.]] * 2)
    rotated = fixed.copy()
    rotated[1, 3:] = quat
    source = replace(
        _source(), member_a_poses_xyzw=fixed,
        member_b_poses_xyzw=rotated,
        tangential_force_world_n=np.array([[1., 0., 0.]] * 2))
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    obs = replace(_observation(source), group_objects=objects)
    plan = standalone_friction_plan(obs, source, objects)
    compiled = plan.groups[0].compiled
    port = next(item for item in compiled.spec.elements
                if item.id == "B.plate").ports[0]
    np.testing.assert_allclose(port.group_normal, (0.0, 0.0, 1.0))
    np.testing.assert_allclose(port.group_direction, (1.0, 0.0, 0.0))
    bank = ModalBank(
        np.array([1000., 1001., 1002.]), np.full(3, 0.2), np.ones(3),
        np.ones(3, dtype=complex), np.zeros((0, 3)), ("x", "y", "z"),
        np.full(3, 0.01), radiation_resistance=np.full(3, 0.1))
    mapping = np.array([[0., 0., 0.], [0., 0., 0.], [0., -1., -1.]])
    compiled = replace(
        compiled, bank=bank,
        port_vectors={"A.plate.p0": np.zeros((3, 3)),
                      "B.plate.p0": mapping})
    item = replace(plan.groups[0], compiled=compiled)
    plan = replace(plan, groups=(item,))
    prepared = _prepare(_renderer(native_lib), obs, plan)
    rotated_sample = int(0.02 * SR)
    np.testing.assert_allclose(
        prepared.sources[0].banks[0].drive[:, rotated_sample],
        [0., 0., 0.], atol=1.0e-15)
    # The graph is frozen at the first (identity) pose. Its body-frame row
    # has no x component, so a group-axis x force cannot drive it.


def _observation(source):
    from test_friction_render import _observation as observation
    return observation(() if source is None else (source,))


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
    impacts = prepare_friction_impacts(_renderer(native_lib), obs)
    assert len(impacts) == 1
    assert impacts[0].plan.validate_geometry is False


def test_measured_impact_ignores_unrelated_invalid_objects(native_lib):
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.),
               GroupObject("C", _invalid_singleton(), 1.),
               GroupObject("D", _invalid_singleton(), 1.))
    contact = ContactRecord(
        0.0, "A.plate.p0", "B.plate.p0", (0.0, 0.0, 1.0),
        impulse_ns=0.01, duration_s=0.01, peak_force_n=1.0,
        source="automatic")
    event = DiscreteStrikeEvent(0.0, 0.001, contact=contact)
    obs = replace(
        _observation(None), group_objects=objects, group_auto_measured=True,
        group_object_frames=(GroupObjectFrame(0.0, objects),),
        events=(event,))
    impacts = prepare_friction_impacts(_renderer(native_lib), obs)
    assert len(impacts) == 1
    assert [member.id for member in impacts[0].plan.groups[0].group.members
            ] == ["A", "B"]
    assert impacts[0].meta["groups"] == 1
    assert len(impacts[0].banks) == 1


def test_authored_friction_fallback_ignores_unrelated_invalid_group():
    source = _source()
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.),
               GroupObject("C", _invalid_singleton(), 1.),
               GroupObject("D", _invalid_singleton(), 1.))
    hold = cases.hold("A.plate.p0", "B.plate.p0")
    unrelated = cases.hold("C.plate.p0", "D.plate.p0")
    preload = cases.preload(hold)
    unrelated_preload = cases.preload(unrelated)
    obs = replace(
        _observation(source), group_objects=objects,
        group_holds=(hold, unrelated), group_preloads=(
            preload, unrelated_preload),
        group_loads=(BoundaryLoad("C.plate.p0", (0.0, 0.0, -1.0)),))
    plan = source_plan(obs, source, ())
    assert [item.group.id for item in plan.groups] == ["A+B"]
    assert [member.id for member in plan.groups[0].group.members] == [
        "A", "B"]
    assert plan.diagnostics.n_groups == 1


def test_authored_friction_fallback_keeps_connected_assembly():
    source = _source()
    objects = (GroupObject("A", SPEC, 1.),
               GroupObject("B", _vector_spec("p0", "p1"), 1.),
               cases.member("C"))
    holds = (cases.hold("A.plate.p0", "B.plate.p0"),
             cases.hold("B.plate.p1", "C.block.p0"))
    obs = replace(
        _observation(source), group_objects=objects, group_holds=holds,
        group_preloads=tuple(cases.preload(hold) for hold in holds))
    plan = source_plan(obs, source, ())
    assert [item.group.id for item in plan.groups] == ["A+B+C"]
    assert len(plan.groups[0].group.contacts) == 2


def _vector_spec(*port_ids):
    element = SPEC.elements[0]
    ports = tuple(replace(element.ports[0], id=port_id)
                  for port_id in port_ids)
    refs = tuple(f"plate.{port_id}" for port_id in port_ids)
    return AssemblySpec(
        (replace(element, ports=ports),), (), contact_ports=refs,
        support_ports=refs)


def _invalid_singleton():
    element = ElementSpec(
        "plate", "plate", "steel", (0.4, 0.2, 0.002), boundary="clamped",
        thickness_m=0.002, profile=PlateProfile(isotropic_basis=True),
        ports=(PortSpec("p0", "point", radius_m=0.01),))
    spec = AssemblySpec(
        (element,), (), contact_ports=("plate.p0",),
        support_ports=("plate.p0",))
    with pytest.raises(ValueError, match="clamped"):
        compile_assembly(spec)
    return spec
