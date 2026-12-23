"""Generate aligned microphone variants from an independent drive."""

import argparse
from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.field_microphone import (
    Channel, Microphones,
)
from .audio_publication import canonical, checksum, require, stage
from .physical_archive import replay
from .physical_frame import HZ
from .physical_replay import observe


class Receiver:
    """One solver call per verified frame, one query per field sample."""

    def __init__(self, advance, *, channels, rate):
        self.advance = advance
        self.rate = advance.rate
        require(type(self.rate) is int and self.rate > 0,
                "invalid field rate")
        require(self.rate % HZ == 0, "field clock must divide frames")
        self.mics = Microphones(
            (Channel(**c) for c in channels), rate, self.rate,
        )

    def __call__(self, frame, span):
        rows = []

        def emit(time_s, query):
            time = (span.start + len(rows)) / self.rate
            require(abs(time - time_s) < min(1e-9, .1 / self.rate),
                    f"field clock discontinuity at {time}")
            rows.append(self.mics.read(time, query))

        self.advance(frame, emit)
        return np.asarray(rows)


def _metadata(drive, solver, receiver):
    mics = receiver.mics
    scene = drive.scene
    config = dict(rate=mics.rate, channels=list(map(asdict, mics.channels)))
    return dict(
        version=1, kind="offline_variant", solver=solver,
        task=scene["task"], seed=scene["seed"], drive_digest=drive.digest,
        revision=scene["revision"], episode=scene["episode"],
        origin_s=scene["origin"], outcome=canonical(drive.outcome),
        initial_state=scene["state"], control_hz=HZ,
        field_hz=receiver.rate, rate_hz=mics.rate,
        microphones=canonical(config),
    )


def _collect(drive, receiver):
    frames = []
    blocks = []
    for result in observe(drive, receiver, receiver.rate):
        frames.append(result.frame)
        blocks.append(result.values)
    require(len(frames) == drive.count, "incomplete episode")
    spans = [f.samples(receiver.mics.rate) for f in frames]
    pressure, active = receiver.mics.finish(
        np.concatenate(blocks), spans[-1].stop,
    )
    return dict(
        state=np.stack([f.state for f in frames]),
        action=np.stack([f.action for f in frames]),
        frame_index=np.arange(len(frames)), time_s=[f.time_s for f in frames],
        samples=[(s.start, s.stop) for s in spans],
        pressure_pa=pressure, active=active,
    )


def generate(path, config, output, *, solver):
    """Load an explicit trusted factory, never executable archive content.

    factory(drive) returns advance(frame, emit) with integer .rate in Hz.
    Call emit(episode_time_s, query) at each half-open field sample.
    query(xyz) returns pressure and velocity for all world positions.
    """
    require(not Path(output).exists(), "dataset already exists")
    module, name = solver.split(":")
    build = getattr(import_module(module), name)
    with replay(path) as drive:
        receiver = Receiver(build(drive), **config)
        fields = _metadata(drive, solver, receiver)
        fields.update(_collect(drive, receiver))
    digest = checksum(fields)
    with stage(output) as stream:
        np.savez_compressed(stream, archive_digest=digest, **fields)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", required=True, metavar="MODULE:FACTORY")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    print(generate(args.path, config, args.output, solver=args.solver))


if __name__ == "__main__":
    main()
