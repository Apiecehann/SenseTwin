"""Compare force-driven Tap radiation with the original listening clip."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, sosfilt
from scipy.special import j1

from scripts.impact_listening import (
    DISTANCE_M, EFFICIENCY, RATE, energy, panel, replay, report,
)
from scripts.impact_work import strikes
from sensetwin.content.audio_geometry import tap
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import SI_MATERIALS
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_area_mean, _plate_modal_mass, _plate_phi, _table_modes,
)

CLOCK = 6000
STEP = RATE // CLOCK
LENGTH = RATE // 5


def validate(source):
    if str(source["task"]) != "SenseTwin-Sonic-Tap-v0":
        raise ValueError("Expected Tap capture")
    if str(source["support_prior"]) != "wood_medium":
        raise ValueError("Expected Tap wood prior")
    np.testing.assert_allclose(source["support_m"], tap.BOARD_SIZE)
    expected = [
        tap.mass_properties(*tap.striker_mesh(), tap.STRIKER_DENSITY)[0],
        tap.mass_properties(*tap.board_mesh(), tap.BOARD_DENSITY)[0],
    ]
    np.testing.assert_allclose(source["masses"], expected, rtol=1e-5)


def face_radius():
    points, _ = tap.striker_mesh()
    face = points[points[:, 2] == points[:, 2].min()]
    return np.max(np.linalg.norm(face[:, :2], axis=1))


def coupling(geom, point, m, n, radius):
    # Average the sinusoidal shape over a uniformly loaded circular face.
    x, y, _ = geom.dims_m
    kr = np.pi * radius * np.hypot(m / x, n / y)
    phi = _plate_phi(geom, np.array([point]), m, n)[0]
    return phi * 2 * j1(kr) / kr


def bending(force, point, prior, geom, radius):
    # Integrate each load interval against the damped velocity kernel.
    t = np.arange(LENGTH + 1) / RATE
    velocity = np.zeros_like(t)
    work = 0.
    damping = (prior.loss_factor_eta + .024) / 2
    for m, n, hz in _table_modes(prior, geom):
        if hz >= CLOCK / 2:
            continue
        mass = _plate_modal_mass(geom, geom.mass_kg, m, n)
        projection = coupling(geom, point, m, n, radius)
        omega = 2 * np.pi * hz
        wd = omega * np.sqrt(1 - damping**2)
        kernel = np.exp(-damping * omega * t) * np.sin(wd * t) / wd
        response = np.convolve(force, np.diff(kernel))[:LENGTH]
        v = response[:len(force)] * projection / mass
        midpoint = (v + np.r_[0, v[:-1]]) / 2
        work += projection * np.dot(force, midpoint) / RATE
        mean = _plate_area_mean(geom, m, n)
        velocity[1:] -= response * mean * projection / mass
    return np.diff(velocity) * RATE, work


def board_motion(trace, start, stop):
    speed = trace[start:stop + 1, 22].astype(float)
    acceleration = np.diff(speed) * CLOCK
    return np.pad(acceleration, (0, LENGTH // STEP - len(acceleration)))


def cylinder(face):
    top = resample_poly(face, STEP, 1)
    delay = 2 * tap.STRIKER_HALF_HEIGHT * RATE / C_AIR
    ticks = np.arange(len(top))
    return top - np.interp(ticks - delay, ticks, top, left=0.)


def components(source, event, force, motion, radius):
    prior, geom = panel(source)
    area = np.prod(geom.dims_m[:2])
    block = np.pi * radius**2 / source["masses"][0]
    load = np.repeat(force, STEP)
    flex, work = bending(load, event["offset_m"], prior, geom, radius)
    event["modal_work_j"] = work
    face = np.pad(force, (0, len(motion) - len(force)))
    paths = np.array([
        block * cylinder(face),
        area * resample_poly(motion, STEP, 1),
        area * flex,
    ]) * RHO_AIR / (2 * np.pi * DISTANCE_M)
    if not 0 < work <= event["budget_j"]:
        raise ValueError("Invalid modal work")
    paths[2] *= min(1., np.sqrt(EFFICIENCY * work / energy(paths[2])))
    return paths


def bounded(event, paths):
    total = paths.sum(axis=0)
    ceiling = EFFICIENCY * event["budget_j"]
    scale = min(1., np.sqrt(ceiling / energy(total)))
    pressure = scale * total
    isolated = [energy(row * scale) for row in paths]
    event.update(
        striker_j=isolated[0], translation_j=isolated[1],
        bending_j=isolated[2], radiated_j=energy(pressure),
        interference_j=energy(pressure) - sum(isolated),
        pressure_scale=scale,
    )
    if not 0 < event["radiated_j"] <= ceiling * (1 + 1e-12):
        raise ValueError("Invalid joint pressure")
    return pressure


def synthesize(source):
    validate(source)
    traces = source["trials"]
    size = len(traces[0])
    pressure = np.zeros(len(traces) * size * STEP + LENGTH)
    radius = face_radius()
    hits = list(strikes(source))
    ticks = [round(e["start_s"] * CLOCK) for e, _ in hits]
    ticks.append(len(traces) * size)
    for i, (event, force) in enumerate(hits):
        trial, start = divmod(ticks[i], size)
        span = min(LENGTH // STEP, ticks[i + 1] - ticks[i])
        motion = board_motion(traces[trial], start, start + span)
        paths = components(source, event, force, motion, radius)
        offset = ticks[i] * STEP
        pressure[offset:offset + LENGTH] += bounded(event, paths)
    ledger = [event for event, _ in hits]
    if not 0 < energy(pressure) <= sum(e["budget_j"] for e in ledger):
        raise ValueError("Invalid mixed pressure")
    return pressure, ledger


def level(wave):
    # BS.1770 48 kHz K-weighting for metering only, without gating.
    measured = sosfilt([
        [1.53512485958697, -2.69169618940638, 1.19839281085285,
         1, -1.69065929318241, .73248077421585],
        [1, -2, 1, 1, -1.99004745483398, .99007225036621],
    ], wave)
    return np.sqrt(np.mean(measured**2))


def spectrum(wave):
    power = abs(np.fft.rfft(wave))**2
    hz = np.fft.rfftfreq(len(wave), 1 / RATE)
    return dict(
        k_rms_dbfs=20 * np.log10(level(wave)),
        centroid_hz=np.average(hz, weights=power),
        below_400_fraction=power[hz < 400].sum() / power.sum(),
        above_3000_fraction=power[hz > 3000].sum() / power.sum(),
    )


def compare(source):
    wave, ledger = synthesize(source)
    original, _ = replay(source)
    original *= .5 / abs(original).max()
    gain = min(level(original) / level(wave), .95 / abs(wave).max())
    metrics = report(source, ledger, wave, gain)
    height = 2 * tap.STRIKER_HALF_HEIGHT
    material = SI_MATERIALS["aluminum"]
    metrics.update(
        assumptions="Empirical opposing striker faces, aluminum prior, "
                    "measured board motion and forced wood plate. "
                    "Ungated K-weighted comparison. Uncalibrated.",
        masses_kg=source["masses"].tolist(), striker_height_m=height,
        striker_radius_m=tap.STRIKER_RADIUS, face_radius_m=face_radius(),
        axial_estimate_hz=material.wave_speed_m_s / (2 * height),
        efficiency_ceiling=metrics.pop("efficiency"),
        v1=spectrum(original), v2=spectrum(gain * wave),
    )
    return np.rint(32767 * gain * wave).astype("<i2"), metrics


def render(folder):
    capture = folder / "capture.npz"
    with np.load(capture) as source:
        pcm, metrics = compare(source)
    out = folder.with_name("tap_v2")
    if out.resolve() == folder.resolve():
        raise ValueError("Cannot overwrite source")
    out.mkdir(exist_ok=True)
    path = out / "audio.wav"
    wavfile.write(path, RATE, pcm)
    metrics["capture_sha256"] = sha256(capture.read_bytes()).hexdigest()
    metrics["wav_sha256"] = sha256(path.read_bytes()).hexdigest()
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
    print(metrics["v1"], metrics["v2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
