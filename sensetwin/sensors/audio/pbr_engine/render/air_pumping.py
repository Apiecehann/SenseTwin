"""Jointly admit air pumping increments and a completed modal trial."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import fsum, inf

from ..core.point_binding import Binding
from ..physics.air_pumping import Air, Gap, Pulse, increment
from ..physics.prefix_balance import Interaction, State, Trial, Work, advance


@dataclass(frozen=True, slots=True)
class Pump:
    opening_id: str
    interaction: Interaction
    mechanism: str
    evidence: str
    gap: Gap
    air: Air

    def __post_init__(self):
        if self.mechanism not in ("normal", "friction"):
            raise ValueError("unknown stroke mechanism")
        for label in (self.opening_id, self.evidence):
            _require_label(label)
        self.air.stored_j(self.gap)

    def arrival(self, pulse: Pulse, radius_m: float, start_s: float):
        """Return arrival start time and pressure for a stationary receiver."""
        g = self.gap.groove
        if g is None or not g.radius_m <= radius_m < inf:
            raise ValueError("receiver must be outside an open radiator")
        delay = (radius_m - g.radius_m) / self.gap.sound_speed_m_s
        return start_s + delay, pulse.mouth_pa * g.radius_m / radius_m


def _require_label(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("missing opening identity or supply evidence")


@dataclass(frozen=True, slots=True)
class Scene:
    state: State
    pumps: tuple[Pump, ...]

    def __post_init__(self):
        if len({p.opening_id for p in self.pumps}) != len(self.pumps):
            raise ValueError("duplicate opening")


@dataclass(frozen=True, slots=True)
class Accepted:
    scene: Scene
    trial: Trial
    pulses: tuple[Pulse, ...]


def step(scene: Scene, binding: Binding, trial: Trial,
         volumes_m3: tuple[float, ...]) -> Accepted:
    dt = trial.end_s - scene.state.time_s
    pumps = scene.pumps
    pulses = tuple(
        increment(p.gap, p.air, volume, dt)
        for p, volume in zip(pumps, volumes_m3, strict=True))
    funded = _fund(trial, _claims(pumps, pulses))
    state = advance(scene.state, binding, funded)
    updated = tuple(replace(p, air=x.closing) for p, x in zip(pumps, pulses))
    return Accepted(Scene(state, updated), funded, pulses)


def _claims(pumps, pulses):
    claims = defaultdict(lambda: ([], []))
    for pump, pulse in zip(pumps, pulses):
        channel = int(pump.mechanism == "friction")
        claims[pump.interaction][channel].append(max(0., pulse.work_j))
    return {k: Work(*map(fsum, v)) for k, v in claims.items()}


def _unique_contacts(trial):
    contacts = dict(trial.contacts)
    if len(contacts) != len(trial.contacts):
        raise ValueError("duplicate contact")
    return contacts


def _fund(trial, claims):
    contacts = _unique_contacts(trial)
    for key, amounts in claims.items():
        _allocate(contacts, key, amounts)
    if contacts == dict(trial.contacts):
        return trial
    return replace(trial, contacts=tuple(contacts.items()))


def _allocate(contacts, key, amounts):
    if key not in contacts and not any(amounts):
        return
    contact = contacts.get(key)
    if contact is None or any(contact.direct_air_j):
        raise ValueError("missing or already allocated direct air supply")
    contacts[key] = replace(contact, direct_air_j=amounts)


def replay(scene, records):
    """Consume in-memory (binding, trial, closing volumes) records in order."""
    for record in records:
        accepted = step(scene, *record)
        yield accepted
        scene = accepted.scene
