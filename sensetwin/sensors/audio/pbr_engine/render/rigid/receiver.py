"""Which bank a measured-load tail acts on.

The two-body plan states one second bank, so an actuator impulse continuing
after the elastic collision acts on that bank. A group plan states one bank
per group, so the tail belongs to the group that owns the event's ported
face; the plan states that bank per event, and an event whose face owns no
group is refused instead of rendered without its tail.
"""
from __future__ import annotations


def _receiver(plan, index: int):
    """The bank the event's measured-load tail acts on."""
    banks = plan.receiver_banks
    if index < len(banks):
        return banks[index]
    if not banks:
        return plan.body_b
    raise ValueError(
        f"Event {index} has no receiver bank, so its measured-load tail "
        "cannot be placed on a group"
    )
