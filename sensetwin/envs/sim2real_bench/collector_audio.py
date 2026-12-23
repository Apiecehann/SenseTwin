"""One physical Bench synthesis path for collection and driver replay."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from .audio_impact import ContactImpact
from .audio_work import ContactWork
from .collector_audio_mel import waveform_to_causal_logmel
from .collector_audio_pbr import (
    CENTER,
    render_contacts,
)


def _impact(row):
    from .audio_solver import SolvedStrike

    impact = ContactImpact(
        row["time"], row["energy"], row["pair"], row["closing"],
        row["slip"], row["kind"], row["source"], row["position_m"],
    )
    if "surfaces" in row:
        return SolvedStrike(**vars(impact), surfaces=row["surfaces"])
    return impact


def _events(impulses, impacts):
    remaining = Counter((event.time_s, event.energy_j) for event in impacts)
    events = list(impacts)
    for time, energy, *_ in impulses:
        key = time, energy
        if remaining[key]:
            remaining[key] -= 1
            continue
        events.append(ContactImpact(
            time, energy, "authored", 0, 0, source="authored",
            position_m=CENTER,
        ))
    return sorted(events, key=lambda event: event.time_s)


def render_driver(path, audio_meta, seed=None):
    """Read a preview or collector NPZ and return mix, stems and metadata."""
    with np.load(path, allow_pickle=False) as data:
        rows = json.loads(data["friction_json"].item())
        recorded = int(data["audio_seed"].item())
        work = [ContactWork(**row) for row in rows]
        records = json.loads(str(data.get("impact_events_json", "[]")))
        impacts = [_impact(row) for row in records]
        impulses = zip(
            data["impulse_times"], data["impulse_energy_j"], strict=True,
        )
        events = _events(impulses, impacts)
        duration = float(data["duration_s"].item())
    chosen = recorded if seed is None else seed
    return render_contacts(audio_meta, duration, chosen, events, work)


def synthesize_fast_audio_mel(
    audio_meta, impulses, duration_s, total_steps, seed, *, friction, impacts,
) -> np.ndarray:
    """Convert the same PBR listener waveform used in preview to Log-Mel."""
    events = _events(impulses, impacts)
    wave, *_ = render_contacts(audio_meta, duration_s, seed, events, friction)
    return waveform_to_causal_logmel(wave, total_steps)
