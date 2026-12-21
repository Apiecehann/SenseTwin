"""Route the contact law's plastic recoil to group pickup rows."""
from __future__ import annotations

import numpy as np


def driven_pickups(plan, impact):
    """Pass prescribed rows unchanged and apply each rebound law once."""
    scales = np.array([_recoil(contact) for contact in impact.contacts])
    return {item.group.id: item.pickups * scales[:, None]
            for item in plan.groups}


def _recoil(contact):
    if contact.measured_load is not None:
        return 1.0
    return contact.drive_scale
