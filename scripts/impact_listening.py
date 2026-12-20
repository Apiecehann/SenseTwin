"""Replay measured force pulses with empirical support radiation."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from scripts.impact_work import strikes
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import SI_MATERIALS
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_phi, _table_modes,
)

RATE = 48000
EFFICIENCY = 0.00001
DISTANCE_M = 1.0


def panel(source):
    dims = tuple(source["support_m"])
    mass = source["masses"][1]
    material = SI_MATERIALS[str(source["support_prior"])]
    prior = replace(material, density_kg_m3=mass / np.prod(dims))
    geometry = BodyGeometrySpec(prior, "flat_plate", mass, dims, dims[2])
    return prior, geometry


def vibration(event, prior, geometry):
    # Modal velocity after a short local compression at the strike site.
    point = np.array([event["offset_m"]])
    t = np.arange(RATE // 5) / RATE
    wave = np.zeros_like(t)
    loss = prior.loss_factor_eta + .024  # empirical mounting loss
    for m, n, hz in _table_modes(prior, geometry):
        phi = _plate_phi(geometry, point, m, n)[0]
        phase = 2 * np.pi * hz * t
        weight = phi / np.sqrt(m * n)
        wave += weight * np.sin(phase) * np.exp(-.5 * loss * phase)
    return wave


def pulse(force):
    # A compact pressure transient follows the measured load derivative.
    observed = np.r_[0, force, 0]
    times = np.arange(len(observed)) * 8
    up = np.interp(np.arange(times[-1] + 1), times, observed)
    # Smooth the solver sampling edges with a causal contact window.
    window = np.hanning(24)
    return np.convolve(np.diff(up, prepend=0), window / window.sum())


def unit(wave):
    scale = np.linalg.norm(wave)
    if not 0 < scale < np.inf:
        raise ValueError("Missing or invalid excitation")
    return wave / scale


def energy(pressure):
    area = 4 * np.pi * DISTANCE_M**2
    return area * np.sum(pressure**2) / (RATE * AIR_IMPEDANCE)


def radiation(event, force, prior, geometry):
    ring = unit(vibration(event, prior, geometry))
    direct = unit(pulse(force))
    # Sharper attacks couple more strongly to flexural modes.
    rise = event["peak_n"] / event["impulse_ns"]
    wave = (rise / 350) * ring
    wave[:len(direct)] += direct
    allowance = EFFICIENCY * event["budget_j"]
    pressure = wave * np.sqrt(allowance / energy(wave))
    event["radiated_j"] = energy(pressure)
    if not 0 < event["radiated_j"] <= event["budget_j"]:
        raise ValueError("Impact energy exceeded")
    return pressure


def replay(source):
    prior, geometry = panel(source)
    count, length, _ = source["trials"].shape
    pressure = np.zeros(count * length * 8 + RATE // 5)
    ledger = []
    for event, force in strikes(source):
        wave = radiation(event, force, prior, geometry)
        offset = round(event["start_s"] * RATE)
        pressure[offset:offset + len(wave)] += wave
        ledger.append(event)
    allowance = sum(e["budget_j"] for e in ledger)
    if not 0 < energy(pressure) <= allowance:
        raise ValueError("Missing impacts or excess radiation")
    return pressure, ledger


def report(source, ledger, wave, gain):
    return dict(
        task=str(source["task"]), device=str(source["device"]),
        release_z_m=source["release_z_m"].tolist(), seed=int(source["seed"]),
        pair=["AudioSpecimen", "AudioSupport"], solver="Newton MJWarp",
        support_prior=str(source["support_prior"]),
        sample_rate=RATE, solver_dt_s=float(source["dt"]),
        assumptions="Controlled drops, no grasp. Empirical mounted plate "
                    "and differentiated force. Support material assumed. "
                    "Vertical motion only. Uncalibrated mono listening.",
        events=ledger, radiated_j=energy(wave), efficiency=EFFICIENCY,
        budget_j=sum(row["budget_j"] for row in ledger),
        pressure_peak_pa=abs(wave).max(), reference_m=DISTANCE_M,
        playback_gain_per_pa=gain,
        peak_dbfs=20 * np.log10(gain * abs(wave).max()),
        rms_dbfs=10 * np.log10(np.mean((gain * wave)**2)),
        duration_s=len(wave) / RATE,
    )


def render(folder):
    capture = folder / "capture.npz"
    with np.load(capture) as source:
        wave, ledger = replay(source)
        gain = .50 / abs(wave).max()
        metrics = report(source, ledger, wave, gain)
    metrics["capture_sha256"] = sha256(capture.read_bytes()).hexdigest()
    path = folder / "audio.wav"
    wavfile.write(path, RATE, np.rint(32767 * gain * wave).astype("<i2"))
    metrics["wav_sha256"] = sha256(path.read_bytes()).hexdigest()
    (folder / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
    print(folder, len(ledger), metrics["radiated_j"], gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="+", type=Path)
    for path in parser.parse_args().folder:
        render(path)
