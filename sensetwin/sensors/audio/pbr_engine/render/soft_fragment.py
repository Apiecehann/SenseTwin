"""Partition a delayed fragment contact and release direct transmission."""
from collections import defaultdict
from dataclasses import dataclass, replace
import math

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from ..core.contact_law import reduced_modulus
from .kernels.soft_packets import packet_train
from .listener import current_listener
from .rigid import modal


@dataclass(frozen=True)
class Fragment:
    event: object
    mass: float
    moving: object
    wall: object

    @property
    def transmitted(self):
        z = math.sqrt(self.wall.density_kg_m3 * self.wall.contact_modulus_pa)
        return 4 * AIR_IMPEDANCE * z / (z + AIR_IMPEDANCE)**2

    @property
    def half(self):
        work = .5 * self.event.energy_j * (1 - self.transmitted)
        return replace(self.event, energy_j=work)

    def pulse(self, count, event, ports=()):
        volume = self.mass / self.moving.density_kg_m3
        params = dict(
            moving_mass=self.mass, clip_end=count / SR, out=range(count),
            radius=(3 * volume / (4 * math.pi))**(1/3),
            stiffness=reduced_modulus(self.moving, self.wall))
        return modal._event_pulse(event, params, ports)


def _location(event):
    return () if event.position_m is None else tuple(event.position_m)


def _emitters(fragments, count):
    locations = {}
    fields = defaultdict(list)
    for fragment in fragments:
        event = fragment.event
        packet = fragment.pulse(count, event)
        if packet is None:
            continue
        at, pulse, _ = packet
        key = _location(event)
        locations.setdefault(key, event)
        wave = math.sqrt(fragment.transmitted * event.energy_j)
        edge = np.diff(pulse, prepend=0., append=0.)
        fields[key].append((at, wave, edge))
    return locations, fields


def direct_pressure(fragments, count, observe):
    locations, fields = _emitters(fragments, count)
    scale = math.sqrt(SR * AIR_IMPEDANCE / (4 * math.pi))
    out = np.zeros(count)
    for key, pulses in fields.items():
        source = scale * packet_train(count, pulses)
        if observe is not None:
            observe(key, source.copy())
        out += _project(source, locations[key])
    return out


def _project(source, event):
    if current_listener() is None:
        return source
    return modal._event_listener_source(source, event)
