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
    radiation_geometry_warp, radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.render import point_interval


class Audit:
    count = 0

    def omit_pressure(self, *args):
        self.count += 1
        return {}, {}, {}, {}, {}


def replay(folder, audit):
    contacts = open_automatic_contacts(folder / "automatic_contacts.npz")
    counts = IntervalCounts()
    with open_observation_artifact(folder / "audio_observation.npz") as obs:
        contacts.validate_for_replay(obs.n_samples, SR)
        windows = applied_intervals(contacts, obs, (counts, counts))
        verify(windows, audit)
    if audit.count != 108000:
        raise ValueError(f"expected 108000 prefixes, got {audit.count}")
    print("verified", audit.count,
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
        patch.object(point_interval, "readout", audit.omit_pressure),
    ):
        replay(folder, audit)


if __name__ == "__main__":
    main()
