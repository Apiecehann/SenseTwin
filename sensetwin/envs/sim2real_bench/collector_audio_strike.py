"""Propagate the complete one-metre Bench strike once from its contact."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.listener import (
    build_listener_track,
)
from sensetwin.sensors.audio.pbr_engine.render.listener_geometry import (
    retarded_geometry,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    pressure_samples,
)


def propagate(wave, position, listener):
    # Include the previous silent sample at the opening clip boundary.
    distance, at = retarded_geometry(position, listener, len(wave))
    axis = np.arange(-1, len(wave))
    values = np.interp(at, axis, np.r_[0., wave], left=0., right=0.)
    return values / distance


def render_strikes(obs, render):
    """Delay the modal onset and the compact front together."""
    track = build_listener_track(obs.microphones, obs.microphone_frames,
                                 obs.n_samples, obs.duration_s)
    listener, = track.contexts
    source = replace(obs, microphones=(), microphone_frames=())
    pressure = np.zeros(obs.n_samples)
    voices = []
    for event in obs.events:
        wave, meta = render(replace(source, events=[event]))
        pressure += propagate(wave[0], event.position_m, listener)
        voices.append(meta)
    return pressure_samples(pressure)[None], dict(
        mechanism=obs.mechanism_kind, events_count=len(voices),
        microphone_ids=[listener.spec.id], moving=False,
        propagation="compact from measured strike position",
        source_responses=voices)
