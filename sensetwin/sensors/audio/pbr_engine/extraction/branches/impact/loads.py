"""Impact branch: a measured load packet as the holds that follow a strike."""
from __future__ import annotations

from ....core.contact_record import ContactRecord


def read_load_holds(ctx, event):
    """Read one event's load packet into hold records.

    A bin carries a measured impulse over a span. The bin that starts no later
    than the event is the strike's summary; every bin the event keeps past that
    point is a sustained contact the strike left behind, so it becomes its own
    record instead of an extra row on the strike.
    """
    index = event.get("bin_120hz")
    if index is None or index not in ctx.loads or index in ctx.claimed_bins:
        return None, ()
    return ctx.loads[index], tuple(_spans(ctx, index))


def _spans(ctx, index):
    """The hold records the packet at one bin leaves behind, in time order."""
    holds = []
    seat = 0.0
    cur_idx = index
    while _is_load_bin(ctx, cur_idx, holds):
        impulse, duration, _peak, stamp, depth = ctx.loads[cur_idx]
        ctx.claimed_bins.add(cur_idx)
        if depth > 0.0 and impulse > 0.0:
            seat = depth * duration / impulse
        hold = _span(ctx, impulse, duration, stamp, seat)
        if hold is not None:
            holds.append(hold)
        cur_idx += 1
    return holds


def _span(ctx, impulse, duration, stamp, seat):
    """One bin as a hold, clipped so it cannot start before the strike."""
    start = max(stamp, ctx.te)
    eff_dur = max(0.0, stamp + duration - start)
    if eff_dur <= 0.0:
        return None
    return ContactRecord.sustained(start, eff_dur, impulse / duration, seat)


def _is_load_bin(ctx, cur_idx, holds):
    """Whether the bin still belongs to this event's contact."""
    if cur_idx not in ctx.loads or cur_idx in ctx.claimed_bins:
        return False
    return not holds or cur_idx not in ctx.event_bins
