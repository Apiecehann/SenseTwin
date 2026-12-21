"""Store observer inputs and repeat strike detection from a fresh state."""

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np

from .audio_contact_samples import ContactAudioObserver
from .collector_entities import (
    CONTACT_FIELDS, _read_contacts, valid_body_state,
)


def model_inputs(observer):
    if observer.com is None:
        raise RuntimeError("missing Bench body COM")
    return dict(
        shape_label=observer.labels, shape_world=observer.world.tolist(),
        shape_body=observer.body.tolist(), body_com=observer.com.tolist(),
    )


def snapshot(time_s, motion, contacts):
    count = contacts["count"]
    poses, twists = motion
    rows = {key: value[:count].copy() for key, value in contacts.items()
            if key in CONTACT_FIELDS}
    return dict(time_s=time_s, poses=poses, twists=twists,
                rigid_contact_count=count, **rows)


def pack(samples, header):
    if len(samples) != header["advances"]:
        raise ValueError("incomplete Bench impact evidence")
    return {f"strike.{i}.{key}": value
            for i, row in enumerate(samples) for key, value in row.items()}


def unpack(fields, header, index):
    steps = header["advances"]
    dt = header["duration"] / steps
    for i in range(steps):
        prefix = f"strike.{i}."
        row = {k[len(prefix):]: v for k, v in fields.items()
               if k.startswith(prefix)}
        yield _restore(row, index / 30 + i * dt)


def _restore(row, expected):
    time_s = float(row.get("time_s", np.nan))
    if not np.isclose(time_s, expected, atol=1e-10, rtol=0):
        raise ValueError("invalid Bench impact clock")
    motion = valid_body_state(row.get("poses"), row.get("twists"))
    if motion is None or "rigid_contact_count" not in row:
        raise ValueError("missing Bench impact inputs")
    _check_size(row)
    return time_s, motion, _read_contacts(SimpleNamespace(**row))


def _check_size(row):
    count = row["rigid_contact_count"].item()
    for name in CONTACT_FIELDS:
        if len(row.get(name, ())) != count:
            raise ValueError(f"Bench impact count mismatch for {name}")


def fresh_observer(meta):
    model = SimpleNamespace(**meta.observer_model)
    manager = SimpleNamespace(get_model=lambda: model)
    observer = ContactAudioObserver(manager, ())
    observer.specs = meta.specs
    observer.strict = True
    observer.legacy = not getattr(meta, "solver_drive", False)
    return observer


def reconstruct(observer, batch):
    for time_s, motion, contacts in batch.samples:
        observer.pre_step = motion
        observer.observe(time_s, contacts, 0)
    strikes, _ = observer.drain()
    if observer.legacy:
        strikes = [replace(row, energy_j=saved["energy_j"])
                   for row, saved in zip(strikes, batch.impacts, strict=True)]
    _verify(strikes, batch.impacts)
    return strikes


def _verify(strikes, expected):
    actual = json.loads(json.dumps([asdict(row) for row in strikes]))
    if actual != expected:
        raise ValueError("Bench strike replay mismatch")
