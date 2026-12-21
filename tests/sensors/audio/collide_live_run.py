"""Run python -m tests.sensors.audio.collide_live_run OUT [--steps 540].

Use the release native library and a 6 kHz simulation. Capture one
committed ADC block per live interval and attach independent acquisition
to collection's offline pressure render, upstream of the WAV writer.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from scripts import collect
from scripts.collect_wave import CollectWave
from sensetwin.envs.audio_sensed import prepare_online_audio
from sensetwin.learning.visualization import render_driver
from sensetwin.sensors.audio import strict_session
from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.automatic_contact_interval_schema import version
from sensetwin.sensors.audio.online_pbr import (
    CausalMel, OnlinePBR, feature_patches,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def links(step):
    report = step.verified.measurement.transmission
    return len(report.traces) if report is not None else 0


class Capture:
    def __init__(self, label):
        self.label = label
        self.started = monotonic()
        self.substeps = self.links = 0
        self.adc, self.pressure, self.features = [], [], []

    def count(self, steps):
        binding = steps[-1].normals.binding
        require(version(binding.contact_points()) == 3, "expected v3")
        require(len(steps) == 200, "expected 200 substeps per interval")
        self.substeps += len(steps)
        self.links += sum(map(links, steps))

    def append(self, pressure, digital, patches, renderer):
        require(pressure.shape[1] == 1600, "expected 30 Hz control")
        require(digital.codes.dtype == np.int32, "expected raw codes")
        self.pressure.append(pressure.copy())
        self.adc.append(digital.codes.copy())
        self.features.append(np.stack(patches))
        self.last = renderer.previous.verified
        self.energy = renderer.energy
        if len(self.adc) % 25 == 0:
            self.progress()

    def progress(self):
        print(self.label, len(self.adc), "intervals", self.substeps,
              "v3 substeps", self.links, "links",
              round(monotonic() - self.started, 2), "s", flush=True)

    def save(self, path, steps):
        self.progress()
        require(len(self.adc) == steps, "incomplete ADC")
        require(self.substeps == steps * 200, "incomplete point solve")
        require(self.links > 0, "no linear transmission")
        self.data = dict(
            adc=np.concatenate(self.adc, axis=1),
            pressure_pa=np.concatenate(self.pressure, axis=1),
            mel=np.stack(self.features))
        np.savez(path / self.label, **self.data)
        for name, data in self.data.items():
            require(np.isfinite(data).all(), f"nonfinite {name}")
            print(self.label, name, data.shape, sha256(data).hexdigest())


def check_state(first, second):
    require(first.state == second.state, "different final energy state")
    a, b = first.measurement, second.measurement
    require(a.terminal.keys() == b.terminal.keys(), "bank identity")
    for key, state in a.terminal.items():
        np.testing.assert_array_equal(state, b.terminal[key], strict=True)
    require(extensions(a) == extensions(b), "different contact extensions")
    print(len(a.terminal), "banks", len(extensions(a)), "closing links")


def extensions(measurement):
    report = measurement.transmission
    if report is None:
        return {}
    return {k: v.extension_m for k, v in report.closing.items()}


def compare(live, replay):
    for name, values in live.data.items():
        other = replay.data[name]
        delta = values.astype(float) - other
        print(name, np.count_nonzero(delta), "differences, max abs",
              np.max(abs(delta)), "live peak", np.max(abs(values)))
    for name, values in live.data.items():
        np.testing.assert_array_equal(
            values, replay.data[name], strict=True, err_msg=name)
    require(live.links == replay.links, "different transmission counts")
    check_state(live.last, replay.last)
    require(live.energy == replay.energy, "different energy totals")
    print("Matched live and replay", live.energy.metrics())


class Replay(Capture):
    def __init__(self, shapes):
        super().__init__("replay")
        self.features_in = tuple(CausalMel(*shape) for shape in shapes)

    def observe(self, session, window):
        source = session.renderer
        if window.start_sample == 0:
            obs = window.observation
            source.models = tuple(mic.model for mic in obs.microphones)
            self.acquisition = Acquisition(
                source.models, seed=obs.microphone_seed)
        pressure = _pressure(session, window)
        digital = self.acquisition.process(source.acquisition_pa)
        features = feature_patches(self.features_in, digital.samples)
        self.append(pressure, digital, features, source)
        return pressure


_pressure = render_driver._pressure


def run(out, steps):
    commit = CollectWave.commit
    process = OnlinePBR.process
    export = collect.export_audio
    measure = strict_session.render_measured_interval
    active = live = Capture("live")

    def finish(wave, actions, capture, result, step):
        # Policy reads are pre-step. Consume the final solved batch live.
        if step == steps - 1:
            prepare_online_audio(wave.session.env)
        commit(wave, actions, capture, result, step)

    def online(client, batch):
        result = process(client, batch)
        pressure, patches = result
        live.append(pressure, client.digital, patches, client.session.renderer)
        return result

    def measured(*args, **kwargs):
        result = measure(*args, **kwargs)
        active.count(result)
        return result

    def offline(*args):
        nonlocal active
        live.save(out, steps)
        active = Replay(patch.shape for patch in live.features[0])
        with patch.object(render_driver, "_pressure", active.observe):
            result = export(*args)
        active.save(out, steps)
        compare(live, active)
        return result

    with (
        patch.object(CollectWave, "commit", finish),
        patch.object(OnlinePBR, "process", online),
        patch.object(strict_session, "render_measured_interval", measured),
        patch.object(collect, "export_audio", offline),
    ):
        require(collect.main(arguments(out, steps)) == 0, "collection failed")
    require(active is not live, "missing replay")


def arguments(out, steps):
    return [
        "--task", "SenseTwin-Sonic-Collide-v0", "--robot", "franka_panda",
        "--controller", "audio_collide", "--audio-renderer", "pbr",
        "--episodes", "1", "--max-steps", str(steps), "--seed", "42",
        "--rigid-work", "off", "--no-tactile", "--width", "64",
        "--height", "64", "--no-wrist", "--no-second-scene",
        "--out", str(out),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=540)
    args = parser.parse_args()
    os.environ["SENSETWIN_TIMESTEP_HZ"] = "6000"
    run(args.out, args.steps)
