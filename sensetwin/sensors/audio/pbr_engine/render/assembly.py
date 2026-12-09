"""Render an authored assembly through the existing modal impulse kernel."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..material.si.catalog import resolve_si_material
from ..physics.graph import compile_assembly
from ..physics.graph.port_signal import contact_row


class AssemblyMixin:
    """Mechanism entry point for ``assembly_impact`` observations."""

    def _render_assembly_impact(self, obs):
        spec = obs.assembly_spec
        if spec is None:
            raise ValueError("assembly_impact requires an assembly_spec")
        compiled = compile_assembly(spec)
        n = obs.n_samples
        if not obs.events:
            return np.zeros(n, dtype=np.float32), {
                "active": True, "mechanism": obs.mechanism_kind,
                "modes": len(compiled.bank.frequency_hz),
            }
        rows = []
        for event in obs.events:
            if event.contact is None or not event.port_id:
                raise ValueError("Every assembly event needs a contact port")
            row, sign = contact_row(compiled, event.contact)
            rows.append(compiled.bank.per_event_pickup_gains[row] * sign)
        bank = replace(compiled.bank, per_event_pickup_gains=np.asarray(rows))
        material = resolve_si_material(obs.primary_material)
        receiver = compiled.primary_material or material
        audio = self._render_modal_impacts(
            bank, obs.events, n, obs.mass_kg, material, receiver,
            include_direct=False,
        )
        return audio.astype(np.float32), {
            "active": True,
            "mechanism": obs.mechanism_kind,
            "modes": len(bank.frequency_hz),
            "assembly_rank": compiled.diagnostics.rank,
        }
