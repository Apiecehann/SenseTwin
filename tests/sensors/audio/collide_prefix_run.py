"""Run with python -m tests.sensors.audio.collide_prefix_run EPISODE.

Use a 6 kHz Collide capture directory. Verify mechanics only, with a
world-fixed diagnostic microphone and pressure readout omitted.
"""

import argparse
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.learning.visualization.replay_intervals import applied_intervals
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_point_scene import (
    render_measured_interval,
)
from sensetwin.sensors.audio.online_pbr import (
    IntervalCounts, SR, contact_renderer,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneSpec
from sensetwin.sensors.audio.pbr_engine.physics import (
    prefix_balance, radiation_geometry_warp, radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.render import point_trial


PAIR = (0, (72, 75))


class Audit:
    """Observe the original joint assessment without changing its result."""

    count = stalls = 0

    def __init__(self):
        self.original = prefix_balance.assess

    def assess(self, state, binding, trial):
        result, checks = self.original(state, binding, trial)
        if any(value > limit for value, limit in checks.values()):
            report_failure(state, binding, trial)
        location = binding.sample_index, trial.substep_index
        self.observe(location, checks)
        return result, checks

    def observe(self, location, checks):
        joint = checks.get((PAIR, "joint"))
        if location == (521, 179):
            print("checkpoint", location, PAIR, "excess/limit J", joint)
        if joint is not None:
            self.check(location, *joint)

    def check(self, location, excess, limit):
        if 0 < excess <= limit:
            self.stalls += 1
            if self.stalls == 1:
                print("first stall", location, PAIR, excess, limit, "J")

    def omit_pressure(self, *args):
        self.count += 1
        return {}, {}, {}, {}


def report_failure(state, binding, trial):
    step = binding.clock[trial.substep_index]
    print("opening J", state.unallocated)
    for face in step.faces:
        print("face", face.solve.interaction, face.nominal_a_to_b)
    _, checks = prefix_balance.constraints(state, binding, trial)
    for key, check in checks.items():
        print(key, check, "excess/limit J", check.evaluate())


def replay(folder, audit):
    contacts = open_automatic_contacts(folder / "automatic_contacts.npz")
    counts = IntervalCounts()
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        contacts.validate_for_replay(obs.n_samples, SR)
        windows = applied_intervals(contacts, obs, (counts, counts))
        verify(windows, audit)
    if audit.count != 108000:
        raise ValueError(f"expected 108000 prefixes, got {audit.count}")
    print("verified", audit.count, "stalls", audit.stalls,
          "events", counts.events, "chunks", counts.chunks)


def verify(windows, audit):
    batch = contact_renderer().native_batch
    cache = ComponentBuildCache(cache_assemblies=True)
    microphones = (MicrophoneSpec("diagnostic"),)
    previous = None
    started = monotonic()
    for index, window in enumerate(windows):
        steps = render_measured_interval(
            batch, window.observation, previous=previous,
            microphones=microphones, component_cache=cache,
            observation_start_s=window.start_sample / SR)
        coverage(steps, window)
        previous = steps[-1]
        if index % 25 == 0:
            print(index, audit.count, "prefixes", monotonic() - started, "s")


def coverage(steps, window):
    cursor = window.start_sample
    for item in steps:
        cursor = check_span(item.verified.span, cursor)
    if cursor != window.stop_sample:
        raise ValueError(f"incomplete interval ending at {cursor}")


def check_span(span, cursor):
    if span != slice(cursor, cursor + SR // 6000):
        raise ValueError(f"expected 6 kHz prefix at sample {cursor}")
    return span.stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    folder = parser.parse_args().episode
    print(folder, "CPU mechanics only, pressure readout omitted")
    audit = Audit()
    with (
        patch.object(radiation_warp, "_MIN_GPU_ELEMENTS", float("inf")),
        patch.object(radiation_geometry_warp, "_MIN_GPU_ELEMENTS",
                     float("inf")),
        patch.object(point_trial, "readout", audit.omit_pressure),
        patch.object(prefix_balance, "assess", audit.assess),
    ):
        replay(folder, audit)


if __name__ == "__main__":
    main()
