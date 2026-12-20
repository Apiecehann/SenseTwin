"""Keep prescribed pressure outside generated enclosure credit."""
from dataclasses import replace

import numpy as np


def prescribed_enclosure(plan):
    return bool(plan.enclosure_work_j) and any(
        c.measured_load is not None for c in plan.contacts)


def render_enclosure(renderer, prepared, plan, events, render, audio):
    """Render each class of pulses with its corresponding direct sources."""
    external = np.array([c.measured_load is not None for c in plan.contacts])
    _partition(renderer, prepared, plan, events, render, external, audio)
    if not np.all(external):
        local = np.zeros_like(audio)
        _partition(renderer, prepared, plan, events, render, ~external, local)
        renderer._bound_enclosure_pressure(local, _generated(plan))
        audio += local


def _partition(renderer, prepared, plan, events, render, mask, audio):
    from .mixin import _apply_radiation_events

    pulses = prepared.pulses.copy()
    pulses[~mask] = 0.
    render(renderer, replace(prepared, pulses=pulses), audio)
    direct = tuple(e for e in events if mask[e.event_index])
    _apply_radiation_events(renderer, audio, plan, direct)


def _generated(plan):
    rows = [(c, w) for c, w in zip(plan.contacts, plan.enclosure_work_j)
            if c.measured_load is None]
    contacts, work = zip(*rows)
    return replace(plan, contacts=contacts, enclosure_work_j=work)
