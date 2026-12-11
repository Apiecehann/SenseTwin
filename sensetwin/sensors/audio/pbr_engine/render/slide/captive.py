"""Captive slide mechanism rendering."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from ..constants import GLOBAL_MIC_GAIN
from ..kernels.modes import listener_anchor
from dataclasses import replace
from .captive_parts import (
    _captive_drive,
    _captive_housing,
    _captive_stock,
    _captive_texture,
    _captive_thread,
)


class SlideCaptiveMixin:
    def _render_captive_slide(self, obs, journal, wall):
        """Prescribed slip on a conforming guide excites the moving stock in bending."""
        listener_anchor(obs, "specimen", "support", "receiver")
        speed = abs(obs.slip_speed_48k)
        work = obs.contact_mu*obs.load_n_48k*speed
        if len(obs.power_w_48k):
            work = np.minimum(work, obs.power_w_48k)
        radius = obs.char_length_m/2
        if obs.joint_radius_m is not None:
            radius = obs.joint_radius_m
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid joint radius")
        stock_parts = _captive_stock(obs, journal, radius)
        bank, lead, stock, length, width, gauge, radius = stock_parts
        pressure, drive, modes, release_transmission, bank = _captive_drive(
            self, obs, journal, wall, bank, lead, radius, work)
        pressure, modes, release_transmission = _captive_thread(
            self, obs, journal, pressure, modes, release_transmission,
            drive, radius, width, lead)
        pressure, modes = _captive_housing(
            self, obs, pressure, drive, modes, radius)
        texture, local_share, efficiency = _captive_texture(
            obs, stock, journal, wall, radius, length, width, gauge,
            drive, release_transmission)
        y = GLOBAL_MIC_GAIN*pressure
        impacts = self._render_modal_impacts(
            bank, obs.events, obs.n_samples, obs.mass_kg, journal, wall)
        y += impacts
        tail_energy = local_share*efficiency*SR*AIR_IMPEDANCE
        tail_gain = math.sqrt(tail_energy/(2*math.pi))
        y = math.sqrt(1-local_share)*y + GLOBAL_MIC_GAIN*texture*tail_gain
        credit = self._contact_credit(replace(obs, power_w_48k=work))
        y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*credit)
        return (.84*np.tanh(y/.84)).astype(np.float32), {
            "mechanism": "joint_"+obs.joint_submode,
            "events_count": len(obs.events),
            "modes_hz": modes.tolist(),
        }
