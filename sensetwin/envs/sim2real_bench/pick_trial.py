"""Bind an isolated centre-loaded Newton pick to one native string."""

from dataclasses import dataclass
from math import isclose

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringBlock,
    StringSession,
)
from sensetwin.sim.backends.newton_pick import FreePick
from sensetwin.sim.backends.pick_feedback import Load


@dataclass(frozen=True)
class _TrialState:
    session: StringSession
    block: StringBlock | None = None


def free_string_pick(
    mass, inertia, position, velocity, body, wire, contact, **field,
):
    """Start at equilibrium with the centre relative to the unloaded node."""
    tip = np.asarray(position, dtype=np.float32)
    session = StringSession(
        body, [wire], contact, tip, **field,
    ).enable_response()
    return FreePick(
        mass, inertia, position, velocity, acoustic=_TrialState(session),
    )


def _samples(start, time, dt):
    if not isclose(start / SR, time, abs_tol=1e-13):
        raise ValueError("pick and string clocks disagree")
    count = round(dt * SR)
    if count < 1 or not isclose(count / SR, dt, rel_tol=1e-13):
        raise ValueError("expected whole acoustic intervals")
    return count


def string_trial(state, opening, guess, dt):
    """Run privately from the same sample until Newton adopts the pair."""
    start = state.session.position
    count = _samples(start, opening.time, dt)
    tips = np.linspace(opening.position, guess.position, count + 1)[1:]
    session = state.session.checkpoint()
    block = session.render(start, np.zeros((count, 1)), tips)
    force = np.mean([s.pick_force_n for s in block.intervals], axis=0)
    return Load(
        tuple(force), opening.position, block.audit().contact_j,
        _TrialState(session, block),
    )
