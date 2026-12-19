"""Adapt Bench contact evidence to the PBR rigid two-body model."""

from __future__ import annotations

import os
from collections import defaultdict
from hashlib import blake2s
from pathlib import Path

import numpy as np

from sensetwin.paths import REPO_ROOT
from sensetwin.sensors.audio.pbr_engine import (
    PBRAcousticLibrary,
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.evidence.friction_validation import (
    resolve_observation_contact,
)
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_moving_geometry_warp as radiation,
)
from sensetwin.sensors.audio.pbr_engine.render import spatial

from .collector_audio_scene import CENTER, MIC, _scene


class _BenchLibrary(PBRAcousticLibrary):
    """Bench has no measured surface scans. Use unit macro-grain gain."""

    def eval_scrape_grain_envelope(
        self, strip_name, pos_m_48k, seed, depth=0.20,
    ):
        return np.ones_like(pos_m_48k)


class _BenchRenderer(PBRPhysicalRenderer):
    """Mix the archived realization with the PBR material-pair seed."""

    def _principled_slide(
        self, obs, plan, speed, power, seed, normal_share=None,
        signed_speed=None,
    ):
        return super()._principled_slide(
            obs, plan, speed, power, seed ^ obs.seed, normal_share,
            signed_speed,
        )


def _library_path():
    explicit = os.environ.get("SENSETWIN_PBR_SDT_LIBRARY")
    if explicit:
        return Path(explicit)
    from scripts.build_native import library_path
    return library_path(REPO_ROOT / "build" / "native", "pbr_principled")


def strike(item):
    """Preserve the measured event pose and kinematics."""
    if item.position_m is None:
        raise ValueError("Bench contact impact requires a position")
    return DiscreteStrikeEvent(
        item.time_s, item.energy_j,
        None if item.source == "authored" else item.closing_speed_m_s,
        position_m=tuple(item.position_m),
    )


def _interval(row, count):
    start = round(row.time_s * SR)
    end = round((row.time_s + row.dt_s) * SR)
    if start < 0 or end <= start:
        raise ValueError("Invalid Bench friction interval")
    return slice(start, min(count, end)), end - start


def _work(row):
    work = np.array([
        row.friction_work_j, row.rolling_work_j, row.spin_work_j,
    ])
    if not np.isfinite(work).all() or np.any(work < 0):
        raise ValueError("Expected finite nonnegative dissipated work")
    return work


def _render(renderer, obs):
    resolve_observation_contact(obs)
    with radiation.native_batch_scope(renderer.native_batch):
        channels, details = spatial.render_spatial_48k(renderer, obs)
    return channels[0], details


def _voices(impacts, friction):
    voices = defaultdict(list)
    for item in impacts:
        voices[item.pair_id, "impact"].append(item)
    for row in friction:
        _add_work(voices, row)
    return voices


def _add_work(voices, row):
    for name, work in zip(("slip", "rolling", "spin"), _work(row)):
        if work:
            voices[row.pair_id, name].append(row)


def _drive(obs, rows, kind):
    power = np.zeros(obs.n_samples)
    speed = np.zeros_like(power)
    radius = obs.rolling_radius_m
    for row in rows:
        span, samples = _interval(row, obs.n_samples)
        if power[span].any():
            raise ValueError("Overlapping pair work intervals")
        energy, velocity = _motion(kind, row, radius)
        power[span] = energy * SR / samples
        speed[span] = velocity
    obs.power_w_48k = power
    obs.slip_speed_48k = speed
    _rolling(obs, kind, speed)
    return float(power.sum() / SR)


def _rolling(obs, kind, speed):
    if kind == "rolling":
        obs.is_rolling_cascade = True
        obs.travel_speed_48k = speed
        obs.slip_speed_48k = np.zeros_like(speed)


def _motion(kind, row, radius):
    if kind == "slip":
        return row.friction_work_j, row.slip_speed_m_s
    if kind == "rolling":
        return row.rolling_work_j, radius * row.rolling_speed_rad_s
    return row.spin_work_j, radius * row.spin_speed_rad_s


def _voice(meta, duration, seed, key, rows, *, center=None):
    pair, kind = key
    # Stable independent textures even if a different pair becomes silent.
    label = f"{seed}/{kind}/{pair}".encode()
    local = int.from_bytes(blake2s(label, digest_size=4).digest(), "little")
    point = tuple(rows[0].position_m) if center is None else center
    obs = _scene(meta, duration, local, pair, point)
    if kind == "impact":
        obs.events = list(map(strike, rows))
        return obs, 0.0
    return obs, _drive(obs, rows, kind)


def render_contacts(meta, duration, seed, impacts, friction):
    """Return listener PCM and isolated contributions on one sample clock."""
    renderer = _BenchRenderer(_BenchLibrary(), _library_path())
    impact = np.zeros(round(duration * SR), dtype=np.float32)
    texture = np.zeros_like(impact)
    voices = _voices(impacts, friction)
    totals = dict(slip=0., rolling=0., spin=0.)
    records = []
    for key, rows in sorted(voices.items()):
        pair, kind = key
        obs, work = _voice(meta, duration, seed, key, rows)
        audio, info = _render(renderer, obs)
        records.append(dict(
            pair_id=pair, mechanism=kind, work_j=work, seed=obs.seed,
            geometry=obs.scene_bodies, pbr=info,
        ))
        if kind == "impact":
            impact += audio
        else:
            texture += audio
            totals[kind] += work
    details = dict(
        stem_method="independent pair and mechanism pressure sum",
        macro_grain="unit envelope (no surface scan)",
        engine="PBRPhysicalRenderer", seed=seed, sample_rate=SR,
        microphone_m=MIC, slip_work_j=totals["slip"],
        rolling_work_j=totals["rolling"], spin_work_j=totals["spin"],
        rendered_work_j=sum(totals.values()), events_count=len(impacts),
        geometry="equivalent bodies fixed at first active contact per voice",
        spin_model="tangential travel at equivalent outer radius",
        voices=records,
    )
    return impact + texture, impact, texture, details
