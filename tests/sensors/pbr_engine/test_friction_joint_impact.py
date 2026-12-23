"""Compiled impact and traction on one common modal trajectory."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from test_friction_render import N, SPEC, _renderer, _source, native_lib
from test_native_forced import _invoke_audio, _invoke_energy, _outputs
from test_prepared_automatic_pairwise import _measured_observation
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObject, GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    friction_impacts, friction_prepared, group_prepared,
)
from sensetwin.sensors.audio.pbr_engine.render.angular_budget import (
    signed_work,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_owners import (
    _bank_key, bank_plans,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_plan import (
    standalone_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_windows import (
    local_drive,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_impacts import (
    _pulse_drive,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    _native_modes, _native_quad,
)


def _scene(source):
    obs = _measured_observation()
    objects = tuple(GroupObject(name, SPEC, 1.) for name in ("A", "B"))
    contact = replace(
        obs.events[0].contact, port_a=source.port_a, port_b=source.port_b,
        normal=(0., 0., 1.), peak_force_n=10.)
    event = replace(obs.events[0], contact=contact)
    return replace(
        obs, group_objects=objects, friction_sources=(source,),
        group_object_frames=(GroupObjectFrame(event.time_s, objects),),
        events=(event,))


def _shared(renderer, source=None):
    obs = _scene(_source() if source is None else source)
    plan = standalone_impact_plan(obs, obs.events[0])
    return friction_prepared.prepare_friction_source(
        renderer, obs, plans=((0., obs.duration_s, plan),))


def _loads(prepared):
    part, = prepared.sources[0].banks
    item, = prepared.impacts
    normal = _pulse_drive(item.banks[0], item)
    traction = local_drive(part.drive, part.start, 0, N)
    return part.bank, normal, traction


def _work(bank, total, drive):
    return float(np.sum(signed_work(bank, total, drive)))


def _impact_reference(bank, total, normal):
    """Advance [omega*q, velocity, acceleration input] independently."""
    omega = 2 * np.pi * bank.frequency_hz
    system = np.zeros((len(omega), 3, 3))
    system[:, 0, 1] = omega
    system[:, 1, 0] = -omega
    system[:, 1, 1] = -2 * np.log(1000.) / bank.rt60_s
    system[:, 1, 2] = 1.
    step = expm(system / 48000.)
    state = np.zeros((len(omega), 3))
    work = np.zeros(len(omega))
    for drive, force in zip(total.T, normal.T, strict=True):
        state[:, 2] = drive
        after = np.einsum("ijk,ik->ij", step, state)
        work += bank.mass_kg * force * (after[:, 0] - state[:, 0]) / omega
        state = after
    return float(work.sum())


@pytest.mark.parametrize("force", [3., -6.])
def test_signed_work_includes_cross_terms(native_lib, force):
    prepared = _shared(_renderer(native_lib), _source(force=force))
    bank, normal, traction = _loads(prepared)
    total = normal + traction
    impact = _work(bank, total, normal)
    friction = _work(bank, total, traction)
    assert abs(impact - _work(bank, normal, normal)) > 1.e-10
    assert abs(friction - _work(bank, traction, traction)) > 1.e-10
    # The refined plate basis reverses the normal displacement induced
    # by positive traction during this pulse. Check both signs against
    # direct integration at the recorded onset.
    reference = _impact_reference(bank, total, normal)
    assert reference * force < 0.
    assert impact == pytest.approx(reference, abs=1.e-19)
    meta = prepared.meta
    assert meta["modal_trajectory"]["shared_owners"] == ["A|B"]
    assert meta["impact_input_work_j"] == pytest.approx(impact, abs=1.e-19)
    assert meta["friction_input_work_j"] == pytest.approx(
        friction, abs=1.e-17)
    row, = meta["source_energy"].values()
    assert row["traction_work_j"] == pytest.approx(friction, abs=1.e-17)
    assert meta["impact_clusters"]["prescribed_count"] == 1


def _reference(lib, bank, opening, combined):
    modes = _native_modes(bank)
    args = lib, modes, _native_quad(bank), *opening
    outputs = _outputs(N)
    resistance = bank.radiation_resistance
    assert _invoke_energy(*args, resistance, combined, outputs) == 0
    audio = np.zeros(N)
    assert _invoke_audio(*args, None, None, 0, combined, audio) == 0
    return outputs, audio


def _storage(bank, state):
    q, v = state
    velocity = q * 2. * np.pi * bank.frequency_hz
    return .5 * np.sum(bank.mass_kg * (v**2 + velocity**2))


@pytest.mark.parametrize("start", [0., .02])
def test_single_readout_and_energy_through_terminal_sample(native_lib, start):
    renderer = _renderer(native_lib)
    source = replace(_source(), start_s=start,
                     sample_times_s=np.array([start, start + .02]))
    first = _shared(renderer, source)
    key = _bank_key(first.sources[0].banks[0])
    size = len(first.impacts[0].banks[0].mass_kg)
    opening = np.zeros((2, size))
    opening[1] = .0001
    renderer.modal_state = {key: opening}
    prepared = _shared(renderer, source)
    bank, normal, traction = _loads(prepared)
    expected, audio = _reference(native_lib, bank, opening, normal + traction)
    group_prepared._render_radiation(renderer, prepared.impacts[0], audio)
    pressure, meta = prepared.render_raw(renderer, False)
    np.testing.assert_allclose(pressure, audio, atol=1.e-16, rtol=1.e-10)
    assert set(renderer.modal_state) == {key}
    row, = meta["modal_energy"].values()
    assert row["audited_samples"] == N
    assert row["opening_energy_j"] == pytest.approx(_storage(bank, opening))
    assert row["vibration_energy_j"] == pytest.approx(
        _storage(bank, renderer.modal_state[key]), abs=1.e-20)
    _compare_outputs(expected, row)
    assert meta["friction_loss_energy_j"] == 0.
    assert meta["impact_loss_energy_j"] == 0.


def _compare_outputs(expected, row):
    actual = [row["input_work_j"], row["vibration_energy_j"],
              row["radiated_energy_j"], row["nonradiative_loss_j"]]
    reference = [expected[k][-1] for k in ("work", "energy", "radiated",
                                           "loss")]
    np.testing.assert_allclose(actual, reference, rtol=1.e-9, atol=0.)


def test_direct_transient_tracks_the_continuous_receiver(native_lib):
    renderer = _renderer(native_lib)
    impact, = _shared(renderer).impacts
    direct = replace(impact, radiation=None)
    emitted = np.zeros(N)
    direct.direct_transient.render_into(emitted)
    assert np.any(emitted)
    received = np.zeros(N)
    group_prepared._render_radiation(renderer, direct, received)
    np.testing.assert_array_equal(received, np.r_[np.zeros(48), emitted[:-48]])


def test_incompatible_pair_models_mark_joint_report_incomplete(native_lib):
    renderer = _renderer(native_lib)
    renderer.modal_state = {}
    prepared = friction_prepared.prepare_friction_source(
        renderer, _scene(_source(local=True)))
    bank, = prepared.impacts[0].banks
    friction, = bank_plans(prepared)
    assert len(bank.mass_kg) != len(friction[0].mass_kg)
    audio, meta = prepared.render_raw(renderer, False)
    assert np.any(audio)
    assert len(renderer.modal_state) == 2
    assert meta["modal_trajectory"] == {
        "shared_owners": [], "incomplete_owners": ["A|B"]}
    assert meta["impact_input_work_j"] > 0.
    assert meta["friction_input_work_j"] > 0.


def test_conflicting_radiation_cannot_share_a_mechanical_basis(
        native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    impact, = _shared(renderer).impacts
    original, = impact.banks
    changed = replace(original, radiation_gain=original.radiation_gain + 1.)
    strike = replace(impact, banks=(changed,), joint_drives=())
    monkeypatch.setattr(friction_impacts, "prepare_friction_impacts",
                        lambda *_: (strike,))
    prepared = _shared(renderer)
    assert prepared.meta["modal_trajectory"] == {
        "shared_owners": [], "incomplete_owners": ["A|B"]}
    assert not prepared.impacts[0].joint_drives


def _generated(prepared, allowance):
    contact = prepared.impact.contacts[0]
    speed = np.sqrt(2. * allowance / contact.mass_eff_kg)
    contact = replace(contact, measured_load=None, velocity_m_s=speed)
    return replace(
        prepared,
        impact=replace(prepared.impact, contacts=(contact,)),
        direct=False, direct_transient=None)


def test_generated_strike_charged_for_its_own_cross_work(
        native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    source = _source(force=-6.)
    prepared = _shared(renderer, source)
    bank, normal, traction = _loads(prepared)
    isolated = _work(bank, normal, normal)
    joint = _work(bank, normal + traction, normal)
    assert joint > isolated
    strike = _generated(prepared.impacts[0], (isolated + joint) / 2)
    monkeypatch.setattr(friction_impacts, "prepare_friction_impacts",
                        lambda *_: (strike,))
    with pytest.raises(ModalEnergyError, match="work allowance"):
        _shared(renderer, source)
