"""Admit one measured patch with structural banks and optional pumps."""

from dataclasses import dataclass, replace
from math import pi

from ..physics.prefix_balance import Bank, Contact, Interaction, Trial
from ..physics.soft_response import (
    REST, Channels, Mode, Motion, advance, drives, positive, stored,
)
from . import air_pumping
from .kernels.deform import surface_radiation_efficiency


def patch_mode(material, area_m2, gauge_m, frequency_hz):
    """Use the same patch mass and resistance split as flexural release."""
    eta = material.loss_factor_eta
    positive(area_m2, gauge_m, frequency_hz, eta, material.density_kg_m3)
    share = surface_radiation_efficiency(
        material, area_m2, gauge_m, frequency_hz)
    if not 0 < share < 1:
        raise ValueError("invalid patch radiation share")
    loss = pi * frequency_hz * eta
    return Mode(frequency_hz, loss, loss * share / (1 - share))


@dataclass(frozen=True, slots=True)
class Scene:
    air: air_pumping.Scene
    bank: Bank
    interaction: Interaction
    mode: Mode
    vibration: tuple[complex, ...] = REST

    def __post_init__(self):
        opening = dict(self.air.state.banks).get(self.bank)
        if opening != stored(self.vibration):
            raise ValueError("missing or inconsistent soft bank")
        if self.bank[0] != self.interaction[0]:
            raise ValueError("wrong patch world")


@dataclass(frozen=True, slots=True)
class Accepted:
    scene: Scene
    trial: Trial
    waves: Channels
    pulses: tuple[air_pumping.Pulse, ...]


def _motion(points, measured):
    if not points and measured is None:
        return Motion(0., (), 0., 0., 0.)
    if not points or not isinstance(measured, Motion):
        raise ValueError("missing or unbound patch evidence")
    return measured


def _points(scene, binding, trial):
    if not 0 <= trial.substep_index < len(binding.clock):
        raise ValueError("unknown patch substep")
    current = binding.clock[trial.substep_index]
    return tuple(p for p in current.points
                 if p.participates and p.interaction == scene.interaction)


def step(scene, binding, trial, motion, volumes_m3=()):
    """Trial supplies all other banks and other interactions' contacts."""
    points = _points(scene, binding, trial)
    measured = _motion(points, motion)
    key = scene.interaction
    state = scene.air.state
    opening = dict(state.compression).get(key, 0.)
    inputs, work = drives(points, measured, opening)
    closing, modal, output = advance(
        scene.mode, trial.end_s - state.time_s, scene.vibration,
        inputs, work, key)
    contacts = trial.contacts
    if points:
        contacts += ((key, Contact(measured.compression_j)),)
    proposal = replace(trial, contacts=contacts,
                       banks=trial.banks + ((scene.bank, modal),))
    result = air_pumping.step(scene.air, binding, proposal, volumes_m3)
    updated = replace(scene, air=result.scene, vibration=closing)
    return Accepted(updated, result.trial, output, result.pulses)


def replay(scene, records):
    for record in records:
        result = step(scene, *record)
        yield result
        scene = result.scene
