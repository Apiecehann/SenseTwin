"""Time recorded Collide replay and a matched CPU readout workload.

Run with the repository on PYTHONPATH. Pass the saved pbr/audio directory
and an existing --scratch directory. Use --expect-guard only on 30a796f6.
The independent readout test drives the first 66 recorded poses with seeded
forces, retaining propagation history. Its timing excludes measurement.
Scene setup uses the production CUDA radiation backend. Replay wall time
includes a separate seed-zero ADC check on the omnidirectional channels.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sensetwin.learning.visualization.replay_audio import (
    render_observation_file,
)
from sensetwin.sensors.audio import automatic_contact_point_stream as stream
from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.pbr_engine.physics import prefix_balance
from sensetwin.sensors.audio.pbr_engine.render import point_trial, shared_work
from sensetwin.sensors.audio.strict_session import PointHistory


PREFIX = 66


class Signal:
    def __init__(self):
        self.digest = sha256()
        self.peak = 0.
        self.values = 0

    def add(self, row):
        row = np.asarray(row, dtype="<f8")
        if not np.isfinite(row).all():
            raise ValueError("nonfinite signal")
        self.peak = max(self.peak, float(np.max(abs(row), initial=0.)))
        self.digest.update(row.tobytes())
        self.values += row.size

    def rows(self, rows):
        for key in sorted(rows):
            self.add(rows[key])

    def report(self):
        return dict(values=self.values, peak=self.peak,
                    sha256=self.digest.hexdigest())


class Replay:
    def __init__(self):
        self.advance = stream.advance_point
        self.render = point_trial.readout
        self.pressure = Signal()
        self.terminal = Signal()
        self.adc = Signal()
        self.acquisition = None
        self.frames = []
        self.steps = 0
        self.samples = 0
        self.core_s = 0.
        self.readout_s = 0.

    def step(self, *args):
        start = perf_counter()
        step = self.advance(*args)
        self.core_s += perf_counter() - start
        if step.span.start != self.samples:
            raise ValueError("discontinuous point replay")
        self.pressure.rows(step.pressure)
        self.terminal.rows(step.measurement.terminal)
        self.samples = step.span.stop
        self.steps += 1
        return step

    def readout(self, batch, basis, span, drives, initial, result, scenes,
                previous):
        if len(self.frames) < PREFIX:
            self.frames.append((batch, basis, span, scenes))
        start = perf_counter()
        rows = self.render(batch, basis, span, drives, initial, result,
                           scenes, previous)
        self.readout_s += perf_counter() - start
        return rows

    def convert(self, microphones, signal):
        if self.acquisition is None:
            models = tuple(m.model for m in microphones)
            if any(m.polar_pressure != 1 for m in models):
                raise ValueError("expected omnidirectional microphones")
            self.acquisition = Acquisition(models, seed=0)
        self.adc.add(self.acquisition.process(signal).samples)

    def run(self, audio, out, expect_guard):
        render = PointHistory.render

        def delivery(history, window, position, channels):
            pressure = render(history, window, position, channels)
            self.convert(window.observation.microphones,
                         history.acquisition_pa)
            return pressure

        with (
            patch.object(stream, "advance_point", self.step),
            patch.object(point_trial, "readout", self.readout),
            patch.object(PointHistory, "render", delivery),
        ):
            start = perf_counter()
            status = _render(audio, out, expect_guard)
            elapsed = perf_counter() - start
        self.check(expect_guard)
        return dict(status=status, wall_s=elapsed, steps=self.steps,
                    samples=self.samples, accepted_core_s=self.core_s,
                    readout_s=self.readout_s, pressure=self.pressure.report(),
                    terminal=self.terminal.report(), adc=self.adc.report())

    def check(self, guard):
        steps, adc = (PREFIX, 0) if guard else (600, 9600)
        expected = steps, 8 * steps, 16 * steps, adc
        actual = (self.steps, self.samples,
                  self.pressure.values, self.adc.values)
        if actual != expected:
            raise ValueError(f"observed {actual}, expected {expected}")


def _expected_failure(exc, expect_guard):
    if expect_guard and "capture 0 substep 66 " in str(exc):
        return str(exc)
    raise exc


def _render(audio, out, expect_guard):
    try:
        render_observation_file(
            audio / "audio_observation.npz", out,
            automatic_path=audio / "automatic_contacts.npz")
    except prefix_balance.Infeasible as exc:
        return _expected_failure(exc, expect_guard)
    if expect_guard:
        raise AssertionError("expected prefix rejection")
    return "complete"


def _bank(item, initial):
    bank = item.bank
    return shared_work.BankInput(
        point_trial._native_modes(bank), point_trial._resistance(bank),
        initial)


def _drive(rng, key, size, count):
    held = rng.normal(0., 1e-4, (2, size, 1))
    forces = np.repeat(held, count, axis=2)
    return {(key[0], "benchmark"): shared_work.Drive(*forces)}


def _measure(batch, banks, drives, count):
    if hasattr(shared_work.Measurement, "motion"):
        from sensetwin.sensors.audio.pbr_engine.render import native_port

        return native_port.measure_port(batch, banks, drives, count, {})
    return shared_work.measure_shared(
        batch, banks, drives, samples=count, sample_rate=48000)


def _inputs(rng, frame, initial):
    batch, basis, span, scenes = frame
    count = span.stop - span.start
    banks = {k: _bank(v, initial[k]) for k, v in basis.items()}
    drives = {k: _drive(rng, k, len(v.modes), count)
              for k, v in banks.items()}
    result = _measure(batch, banks, drives, count)
    return batch, basis, span, drives, initial, result, scenes


def matched(frames):
    rng = np.random.default_rng(42)
    initial = {k: np.zeros((2, len(v.bank.mass_kg)))
               for k, v in frames[0][1].items()}
    previous = None
    elapsed = 0.
    pressure, terminal = Signal(), Signal()
    for frame in frames:
        args = _inputs(rng, frame, initial)
        start = perf_counter()
        _, rows, pending, geometry, _ = point_trial.readout(*args, previous)
        elapsed += perf_counter() - start
        previous = SimpleNamespace(pending=pending, geometry=geometry)
        initial = args[5].terminal
        terminal.rows(initial)
        pressure.rows(rows)
    if pressure.peak == 0.:
        raise ValueError("silent matched test")
    return dict(steps=len(frames), readout_s=elapsed,
                terminal=terminal.report(), pressure=pressure.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--expect-guard", action="store_true")
    args = parser.parse_args()
    replay = Replay()
    with TemporaryDirectory(dir=args.scratch) as folder:
        out = Path(folder) / "replay.wav"
        result = replay.run(args.audio, out, args.expect_guard)
    print(json.dumps(dict(replay=result, matched=matched(replay.frames))))


if __name__ == "__main__":
    main()
