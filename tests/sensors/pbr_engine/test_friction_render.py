"""Bilateral friction rendering through assembled vector traction banks."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSource,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.graph.assemble import (
    CompiledAssembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    CompiledGroup, CompiledGroupPlan, Group, GroupDiagnostics, GroupObject,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.namespace import (
    merge, namespaced,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    _render_bank, render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    FrictionRenderError, prepare_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    source_key,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener, listener_gain_track,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import PBRPhysicalRenderer
N = 4800
# Synthetic modal rows are already in world/group axes.
FRAME = np.eye(3)
PORT = PortSpec("p0", "point", radius_m=0.01)
ELEMENT = ElementSpec(
    "plate", "plate", "steel", (0.1, 0.1, 0.01), boundary="free",
    thickness_m=0.01, rigid_body=True, vector_traction=True, ports=(PORT,),
)
SPEC = AssemblySpec((ELEMENT,), (), contact_ports=("plate.p0",),
                    support_ports=("plate.p0",))


def _renderer(lib):
    renderer = PBRPhysicalRenderer.__new__(PBRPhysicalRenderer)
    renderer.sdt_so = lib
    renderer.native_batch = NativeBatch(lib)
    return renderer


def _source(source_id="s", *, force=3.0, power=10.0, position=(0., 0., 0.),
            local=False):
    times = np.array([0.0, 0.02])
    normals = np.tile((0., 0., 1.), (2, 1))
    forces = np.tile((force, 0., 0.), (2, 1))
    fields = dict(
        source_id=source_id, member_a="A", port_a="A.plate.p0",
        member_b="B", port_b="B.plate.p0", start_s=0.0, end_s=0.04,
        n_samples=2, sample_times_s=times, normal=normals,
        normal_load_n=np.full(2, 10.0), slip_speed_m_s=np.ones(2),
        power_w=np.full(2, power), material_a="steel", material_b="steel",
        segment_id=source_id, provenance="synthetic",
        tangential_force_world_n=forces,
    )
    if local:
        moving = np.array([[0., 0., 0., 0., 0., 0., 1.],
                           [.005, 0., 0., 0., 0., 0., 1.]])
        fixed = np.array([[0., 0., 0., 0., 0., 0., 1.]] * 2)
        fields.update(position_body_m=np.zeros((2, 3)), position_member="B",
                      poses_xyzw=moving, member_a_poses_xyzw=fixed,
                      member_b_poses_xyzw=moving)
    else:
        fields["position_world_m"] = np.tile(position, (2, 1))
    return ContinuousFrictionSource(**fields)


def _observation(sources):
    return CausalSceneObservation(
        "group_impact", 0.1, N, 7, contact_mu=0.35,
        friction_sources=tuple(sources),
    )


def _bank(gain=1.0):
    return ModalBank(np.array([1000.]), np.array([0.2]), np.array([1.]),
                     np.array([gain + 0j]), np.zeros((0, 1)), ("mode",),
                     np.array([0.01]), radiation_resistance=np.array([0.1]))


def _radiation(count=1):
    return AssemblyRadiationSource(
        (None,) * count, {}, tuple(np.ones((1, 1)) for _ in range(count)),
        np.array([1000.]), tuple(np.ones(1) for _ in range(count)),
        tuple((float(index), 0., 0.) for index in range(count)), 1,
    )


def _compiled(member, mapping, *, gain=1.0, spec=None, count=1):
    spec = namespaced(member, SPEC) if spec is None else spec
    bank = replace(_bank(gain), radiation_source=_radiation(count))
    return CompiledAssembly(
        bank, {}, SimpleNamespace(rank=1), spec, None,
        radiation_source=_radiation(count),
        port_vectors={f"{member}.plate.p0": np.asarray(mapping, dtype=float)},
        port_vector_frames={f"{member}.plate.p0": FRAME},
    )


def _plan(compiled_groups):
    groups = tuple(CompiledGroup(Group(name, (GroupObject(name, SPEC, 1.),)),
                                 compiled, np.zeros((0, 1)))
                   for name, compiled in compiled_groups)
    diagnostics = GroupDiagnostics(len(groups), 0, 0, (), ())
    return CompiledGroupPlan(groups, (), (), diagnostics)


def _cross_plan():
    return _plan((("A", _compiled("A", [[1., 0., 0.]])),
                  ("B", _compiled("B", [[2., 0., 0.]]))))
def _prepare(renderer, obs, plan=None):
    plan = _cross_plan() if plan is None else plan
    return prepare_friction_source(renderer, obs, plans=((0., 0.1, plan),))


def _listener(position=(2., 0., 0.)):
    positions = np.tile(position, (N, 1))
    quaternions = np.tile((0., 0., 0., 1.), (N, 1))
    return ListenerContext(SimpleNamespace(id="mic"), positions, quaternions,
                           False)


def test_same_group_uses_the_vector_difference(native_lib):
    spec = merge((namespaced("A", SPEC), namespaced("B", SPEC)))
    compiled = _compiled("A", [[0., 1., 0.]], spec=spec, count=2)
    compiled = replace(compiled, port_vectors={
        "A.plate.p0": np.array([[1., 0., 0.]]),
        "B.plate.p0": np.array([[2., 0., 0.]]),
    }, port_vector_frames=dict.fromkeys(("A.plate.p0", "B.plate.p0"), FRAME))
    members = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    group = Group("AB", members)
    item = CompiledGroup(group, compiled, np.zeros((0, 1)))
    diagnostics = GroupDiagnostics(1, 0, 0, (), ())
    plan = CompiledGroupPlan((item,), (), (), diagnostics)
    prepared = _prepare(
        _renderer(native_lib), _observation((_source(),)), plan)
    assert len(prepared.sources[0].banks) == 1
    np.testing.assert_allclose(prepared.sources[0].banks[0].drive[0, :96], 3.)


def test_cross_group_sides_radiate_with_opposite_signs(native_lib):
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((_source(power=1.e6),)))
    first, second = prepared.sources[0].banks
    np.testing.assert_allclose(first.drive[0, :96], -3.)
    np.testing.assert_allclose(second.drive[0, :96], 6.)
    a = _render_bank(renderer, first.bank, first.drive)
    b = _render_bank(renderer, second.bank, second.drive)
    assert np.max(np.abs(a)) > 0.0 and np.max(np.abs(b)) > 0.0
    np.testing.assert_allclose(a, -0.5 * b, rtol=1.e-12, atol=1.e-14)


def test_stop_leaves_zero_drive_and_native_decay(native_lib):
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((_source(),)))
    bank = prepared.sources[0].banks[0]
    stop = int(0.04 * SR)
    assert np.all(bank.drive[:, stop:] == 0.0)
    audio = _render_bank(renderer, bank.bank, bank.drive, n=N)
    assert np.max(np.abs(audio[stop:stop + 480])) > 0.0
    early = np.max(np.abs(audio[stop:stop + 480]))
    assert np.max(np.abs(audio[-480:])) < early


def test_deterministic_sources_are_summed_coherently(native_lib):
    renderer = _renderer(native_lib)
    one, _ = render_prepared_raw(renderer, _prepare(
        renderer, _observation((_source(),))), False)
    two, _ = render_prepared_raw(renderer, _prepare(
        renderer, _observation((_source(), _source("s2")))), False)
    np.testing.assert_allclose(
        two, 2.0 * one, rtol=1.e-12, atol=1.e-14)


def test_each_source_is_limited_by_its_own_power(native_lib):
    renderer = _renderer(native_lib)
    obs = _observation((_source(force=1.e6, power=1.e-6),))
    prepared = _prepare(renderer, obs)
    audio, meta = render_prepared_raw(renderer, prepared, False)
    source = meta["source_energy"][source_key(prepared.sources[0])]
    allowance = float(np.sum(prepared.sources[0].power_w)) / SR
    assert source["input_work_j"] <= allowance * (1.0 + 1.0e-12)
    assert source["scale"] < 1.0
    assert np.all(np.isfinite(audio))


def test_friction_and_impact_work_are_additive_report_fields(native_lib):
    prepared = _prepare(_renderer(native_lib), _observation((_source(),)))
    metadata = prepared.meta
    assert metadata["impact_input_work_j"] == 0.0
    assert metadata["friction_input_work_j"] > 0.0
    assert metadata["friction_input_work_j"] == pytest.approx(sum(
        row["input_work_j"] for row in metadata["modal_energy"].values()))


def test_object_energy_is_microphone_independent(native_lib):
    renderer = _renderer(native_lib)
    obs = _observation((_source("a", position=(1., 0., 0.)),
                        _source("b", position=(2., 0., 0.))))
    prepared = _prepare(renderer, obs)
    token = active_listener.set(_listener((0.5, 0., 0.)))
    try:
        _near, near_meta = render_prepared_raw(renderer, prepared, False)
    finally:
        active_listener.reset(token)
    token = active_listener.set(_listener((10., 0., 0.)))
    try:
        _far, far_meta = render_prepared_raw(renderer, prepared, False)
    finally:
        active_listener.reset(token)
    assert near_meta["modal_energy"] == far_meta["modal_energy"]
    assert near_meta["source_energy"] == far_meta["source_energy"]


def test_direct_texture_requires_a_calibrated_radiation_coefficient(native_lib,
                                                               monkeypatch):
    renderer = _renderer(native_lib)
    obs = _observation((_source(local=True),))
    with pytest.raises(ModalEnergyError, match="calibrated Pa/N"):
        prepare_friction_source(renderer, obs, direct=True,
                                plans=((0., .1, _cross_plan()),))


def test_moving_member_pose_changes_listener_radiation(native_lib):
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((_source(local=True),)))
    token = active_listener.set(_listener())
    try:
        from sensetwin.sensors.audio.pbr_engine.render import friction
        item = prepared.sources[0]
        bank = friction._expanded_bank(item.banks[1].bank, N, item.start)
        gains = listener_gain_track(bank, N)
        audio, _ = render_prepared_raw(renderer, prepared, False)
    finally:
        active_listener.reset(token)
    assert gains[0, 0] != gains[0, -1]
    assert np.max(np.abs(audio)) > 0.0


def test_prepared_plan_is_reused_for_reference_and_listener(native_lib,
                                                            monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import friction_prepared
    renderer = _renderer(native_lib)
    obs = _observation((_source(),))
    plan = _cross_plan()
    monkeypatch.setattr(
        friction_prepared, "_plans", lambda value: ((0., .1, plan),))
    prepared = prepare_source_plan(renderer, obs)
    assert prepared is not None
    reference, _ = prepared.render()
    token = active_listener.set(_listener())
    try:
        listener, _ = prepared.render()
    finally:
        active_listener.reset(token)
    assert reference.shape == listener.shape == (N,)
    assert np.all(np.isfinite(reference)) and np.all(np.isfinite(listener))
    prepared.close()


def test_missing_native_export_and_vector_ports_fail_explicitly(native_lib):
    obs = _observation((_source(),))
    with pytest.raises(FrictionRenderError, match="native PBR batch ABI"):
        prepare_friction_source(SimpleNamespace(sdt_so=SimpleNamespace()), obs,
                                plans=((0., .1, _cross_plan()),))
    compiled = _compiled("A", [[0., 1., 0.]])
    plan = _plan((("A", replace(compiled, port_vectors={},
                                port_vector_frames={})),
                  ("B", _compiled("B", [[0., 1., 0.]]))))
    with pytest.raises(ValueError, match="tangential"):
        _prepare(_renderer(native_lib), obs, plan)
