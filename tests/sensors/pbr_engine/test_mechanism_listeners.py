"""WP7 direct-listener smoke coverage for non-rigid mechanism families."""
from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide import (
    compile_two_body_slide_plan,
)
from sensetwin.sensors.audio.pbr_engine.render import listener
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.kernels import modes, soft
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from fixtures import make_renderer


@pytest.fixture
def renderer():
    value = make_renderer()
    n = int(0.1*SR)
    value._call_fluid_c = lambda **kwargs: .002*np.sin(
        np.arange(n)*.17)*np.sqrt(kwargs["power_w"])
    value._call_lugre_c = lambda **kwargs: .001*np.sin(
        np.arange(n)*.23)*np.sqrt(kwargs["load_48k"])
    return value


@pytest.fixture(autouse=True)
def _listener_state():
    sources = listener._registered_sources.set(())
    try:
        yield
    finally:
        listener._registered_sources.reset(sources)


@contextmanager
def _mic(radius=1.0, moving=False, n=int(0.1*SR)):
    positions = np.zeros((n, 3))
    positions[:, 0] = radius
    if moving:
        positions[:, 0] = np.linspace(radius, 2*radius, n)
    context = listener.ListenerContext(
        MicrophoneSpec("test"), positions,
        np.tile((0., 0., 0., 1.), (n, 1)), moving)
    token = listener.active_listener.set(context)
    try:
        yield context
    finally:
        listener.active_listener.reset(token)


def _obs(kind, **fields):
    n = int(0.1*SR)
    active = np.ones(n)
    defaults = dict(
        duration_s=.1, n_samples=n, seed=19, events=[], contact_mu=.35,
        power_w_48k=.01*active, load_n_48k=2.*active,
        slip_speed_48k=.1*active, travel_speed_48k=.1*active,
        flow_mod_48k=active, bubble_rate_48k=20.*active,
        scene_bodies={"specimen": {"center_m": (0., 0., 0.)}},
    )
    defaults.update(fields)
    if kind == "fluid_basin_stir":
        defaults.update(primary_material="clear_water", fluid_submode="stir")
    elif kind == "granular_flow":
        defaults.update(primary_material="stone", secondary_material="ceramic",
                        granular_submode="mineral_pour")
    elif kind == "soft_deform_fracture":
        defaults.update(primary_material="fabric", soft_submode="fabric_rub",
                        specimen_dims_m=(.14, .09, .002))
    elif kind == "joint_lugre_and_seal":
        defaults.update(primary_material="steel",
                        secondary_material="hardwood", joint_submode="hinge")
    return CausalSceneObservation(kind, **defaults)


def _render(renderer, kind):
    if kind == "planar_guided_slide":
        obs = _obs(
            kind, primary_material="hardwood", secondary_material="hardwood",
            specimen_dims_m=(.1, .1, .05), support_dims_m=(.2, .15, .02))
        a, b, table = renderer._contact_geometry(obs)
        plan = compile_two_body_slide_plan(
            material(a.material), material(b.material), a, b,
            obs.contact_mu, support_table=table)
        return renderer._principled_slide(
            obs, plan, obs.slip_speed_48k, obs.power_w_48k, 3)
    method = {
        "fluid_basin_stir": renderer._render_fluid_basin_stir,
        "granular_flow": renderer._render_granular_flow,
        "soft_deform_fracture": renderer._render_soft_deform_fracture,
        "joint_lugre_and_seal": renderer._render_joint_lugre_and_seal,
    }[kind]
    result = method(_obs(kind))
    return result[0] if isinstance(result, tuple) else result


@pytest.mark.parametrize("kind", [
    "fluid_basin_stir", "granular_flow", "soft_deform_fracture",
    "joint_lugre_and_seal", "planar_guided_slide",
])
@pytest.mark.parametrize("moving", [False, True], ids=["static", "moving"])
def test_mechanism_listener_smoke_and_legacy_parity(kind, moving, renderer):
    legacy = np.asarray(_render(renderer, kind))
    with _mic(moving=moving):
        first = np.asarray(_render(renderer, kind))
        second = np.asarray(_render(renderer, kind))
    assert first.shape == legacy.shape
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    repeated_legacy = np.asarray(_render(renderer, kind))
    np.testing.assert_array_equal(legacy, repeated_legacy)


@pytest.mark.parametrize("kind", [
    "fluid_basin_stir", "granular_flow", "soft_deform_fracture",
    "joint_lugre_and_seal", "planar_guided_slide",
])
def test_mechanism_listener_distance_response(kind, renderer):
    with _mic(.5):
        near = np.asarray(_render(renderer, kind), dtype=float)
    with _mic(4.):
        far = np.asarray(_render(renderer, kind), dtype=float)
    assert np.sum(near**2) > np.sum(far**2)


def test_spatial_slide_pressure_follows_inverse_square(renderer):
    kind = "planar_guided_slide"
    with _mic(0.5):
        near = np.asarray(_render(renderer, kind), dtype=float)
    with _mic(1.0):
        one = np.asarray(_render(renderer, kind), dtype=float)
    with _mic(2.0):
        far = np.asarray(_render(renderer, kind), dtype=float)
    # H2 retarded-time interpolation permits a few-percent finite-window
    # deviation while the physical amplitude remains inversely proportional.
    assert np.sum(near**2) == pytest.approx(4*np.sum(one**2), rel=5.0e-2)
    assert np.sum(one**2) == pytest.approx(4*np.sum(far**2), rel=5.0e-2)


@pytest.mark.parametrize("kind", [
    "fluid_basin_stir", "granular_flow", "soft_deform_fracture",
    "joint_lugre_and_seal", "planar_guided_slide",
])
def test_spatial_mechanism_requires_declared_anchor(
        kind, monkeypatch, renderer):
    original = _obs
    monkeypatch.setitem(
        globals(), "_obs",
        lambda value, **fields: original(
            value, **{**fields, "scene_bodies": {}}))
    with _mic(), pytest.raises(ValueError, match="anchor"):
        _render(renderer, kind)


def test_compact_source_distance_and_delay_are_direct():
    n = int(.02*SR)
    impulse = np.zeros(n)
    impulse[0] = 1.
    radius = 100*C_AIR/SR
    with _mic(radius, n=n):
        output = listener.propagate_compact(impulse, (0., 0., 0.), n)
    assert output[100] == pytest.approx(1/radius, abs=1e-12)
    # H2 retarded-time convergence leaves an 8.4e-15 adjacent residual.
    assert np.count_nonzero(np.abs(output) > 1e-13) == 1


def test_anchor_prefers_event_and_rejects_invalid_center():
    event = SimpleNamespace(position_m=(1., 2., 3.))
    obs = _obs("fluid_basin_stir")
    with _mic():
        np.testing.assert_array_equal(
            modes.listener_anchor(obs, event=event), (1., 2., 3.))
        obs.scene_bodies["specimen"]["center_m"] = (np.nan, 0., 0.)
        with pytest.raises(ValueError, match="Invalid listener source anchor"):
            modes.listener_anchor(obs)


class _GainSource:
    def gain(self, positions, receiver_at):
        return np.array([2.+0.j])

    def gain_track(self, positions, receiver_at, sr):
        return np.linspace(1., 3., len(positions))[None, :]


def _bank():
    return SimpleNamespace(
        frequency_hz=np.array([200.]), rt60_s=np.array([.1]),
        mass_kg=np.array([.1]), radiation_magnitude=np.array([2.]),
        radiation_gain=np.array([2.+0.j]),
        per_event_pickup_gains=np.array([[.5]]),
        radiation_source=_GainSource())


def test_stochastic_modal_magnitude_is_read_at_listener():
    bank = _bank()
    source = np.zeros(128)
    source[0] = 1.
    with _mic(moving=True, n=len(source)):
        actual = modes.driven_modes(source, bank, SR)
    expected = modes._driven_channels(source, bank, SR)[0]*np.linspace(
        1., 3., len(source))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_traction_modes_read_listener_gain_after_filtering():
    bank = _bank()
    force = np.zeros(128)
    renewal = np.zeros(128)
    force[0] = 1.
    with _mic(moving=True, n=len(force)):
        actual = modes.traction_modes(bank, force, renewal, 1000., SR)
    channels = modes._traction_channels(bank, force, renewal, 1000., SR)
    expected = channels[0]*np.linspace(1., 3., len(force))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


def test_modal_impacts_apply_moving_gain_after_source_convolution():
    bank = _bank()
    n = 256
    event = DiscreteStrikeEvent(
        .001, .001, v_impact_m_s=.5, tau_c_s=.001)
    mass = .1
    with _mic(moving=True, n=n):
        actual = RigidPulseMixin._render_modal_impacts(
            bank, [event], n, mass, material("steel"),
            material("hardwood"), include_direct=False)

    at = round(event.time_s*SR)
    width = math.ceil(event.tau_c_s*SR)
    pulse = np.sin(math.pi*(np.arange(width)+.5)/width)
    pulse_norm = pulse/pulse.sum()
    size = min(n-at, math.ceil(bank.rt60_s[0]*SR)+width)
    t = np.arange(size)/SR
    gamma = math.log(1000.)/bank.rt60_s[0]
    omega = 2*math.pi*bank.frequency_hz[0]
    q = gamma/omega
    env = np.exp(-gamma*t)
    velocity = env*(np.cos(omega*t)-q*np.sin(omega*t))
    accel = env*(-2*q*np.cos(omega*t)-(1-q*q)*np.sin(omega*t))
    gains = np.linspace(1., 3., n)[at:at+size]
    velocity = np.convolve(velocity, pulse_norm)[:size]
    accel = np.convolve(accel, pulse_norm)[:size]
    impulse = math.sqrt(2*mass*event.energy_j)
    expected = np.zeros(n)
    expected[at:at+size] = (
        impulse*bank.per_event_pickup_gains[0, 0]/bank.mass_kg[0]
        *(gains*velocity))
    expected *= GLOBAL_MIC_GAIN
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)

    wrong_velocity = env*(np.cos(omega*t)-q*np.sin(omega*t))
    wrong_accel = env*(-2*q*np.cos(omega*t)-(1-q*q)*np.sin(omega*t))
    wrong = np.convolve(gains*wrong_velocity, pulse_norm)[:size]
    assert not np.allclose(actual[at:at+size]/GLOBAL_MIC_GAIN,
                           impulse*.5/bank.mass_kg[0]*wrong,
                           rtol=1e-6, atol=1e-12)


def test_soft_rubbing_projects_diffuse_and_reads_modal_once(monkeypatch):
    obs = _obs("soft_deform_fracture")
    calls = {"project": 0, "modal": 0}

    def project(strength, *args, **kwargs):
        calls["project"] += 1
        return np.asarray(strength)*.25

    def modal(*args, **kwargs):
        calls["modal"] += 1
        return np.ones(obs.n_samples)*.01

    monkeypatch.setattr(soft, "project_source", project)
    monkeypatch.setattr(soft, "driven_modes", modal)
    monkeypatch.setattr(soft, "current_listener", lambda: object())
    output = soft.compliant_rubbing(
        obs, material("fabric"), obs.power_w_48k, SR, obs.seed,
        _bank(), material("hardwood"))
    assert np.isfinite(output).all()
    assert calls == {"project": 1, "modal": 1}
