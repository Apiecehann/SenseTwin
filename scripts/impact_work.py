"""Bound vertical impact work from timed traces of controlled releases."""

import numpy as np


def check_trial(trace, dt):
    if not np.isfinite(trace).all() or trace[:, -1].min() < 0:
        raise ValueError("Invalid state or contact load")
    for offset in (0, 13):
        check_body(trace[:, offset:offset + 13], dt)


def check_body(body, dt):
    delta = np.diff(body[:, :3], axis=0) - dt * body[:-1, 7:10]
    rotation = np.linalg.norm(body[:, 3:7], axis=1)
    if np.max(abs(delta)) > 0.0001 or body[:, 2].min() < 0:
        raise ValueError("Discontinuous motion or body below table")
    if not np.allclose(rotation, 1, atol=1e-4):
        raise ValueError("Invalid orientation")


def loads(handle, count):
    if handle is None:
        return np.zeros(count)
    return np.asarray(handle, dtype=float)


def impact(segment, dt, mass, start, handle=None):
    first, last = segment[0], segment[-1]
    force = segment[:-1, -1]
    impulse = dt * force.sum()
    duration = len(force) * dt
    dv = last[9] - first[9] + duration * 9.81
    external = loads(handle, len(force))
    total = impulse + dt * external.sum()
    if not np.isclose(total, mass * dv, rtol=.025, atol=.0001):
        raise ValueError("Inconsistent vertical momentum")
    loss = mass * (0.5 * (first[9]**2 - last[9]**2)
                   + 9.81 * (first[2] - last[2]))
    compression = dt * np.dot(force, np.maximum(
        segment[:-1, 22] - segment[:-1, 9], 0))
    work = np.dot(external, np.diff(segment[:, 2]))
    budget = min(loss + work, compression)
    if budget <= 0:
        raise ValueError("Non-dissipative impact")
    return dict(
        start_s=start, contact_s=duration, impulse_ns=impulse,
        approach_m_s=first[22] - first[9], peak_n=force.max(),
        compression_j=compression, vertical_loss_j=loss,
        handle_work_j=work, budget_j=budget,
        offset_m=(first[:2] - first[13:15]).tolist(),
    )


def strikes(source):
    dt = float(source["dt"])
    mass = source["masses"][0]
    if not np.isclose(dt, 1 / 6000) or not 0 < mass < 1:
        raise ValueError("Unexpected solver clock or specimen mass")
    handles = source.get("handle_n", [None] * len(source["trials"]))
    for index, trace in enumerate(source["trials"]):
        yield from events(trace.astype(float), index, mass, dt, handles[index])


def moving_contacts(trace):
    loaded = trace[:, -1] > .01
    edges = np.diff(loaded.astype(int), prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    moving = trace[starts, 22] - trace[starts, 9] >= .06
    if not moving.any():
        raise ValueError("No resolved strike during release")
    return zip(starts[moving], ends[moving])


def events(trace, index, mass, dt, handle=None):
    check_trial(trace, dt)
    forces = loads(handle, len(trace))
    for a, b in moving_contacts(trace):
        if b == len(trace):
            raise ValueError("Incomplete contact")
        start = (index * len(trace) + a) * dt
        external = forces[a:b]
        row = impact(trace[a:b + 1], dt, mass, start, external)
        yield row, trace[a:b, -1]
