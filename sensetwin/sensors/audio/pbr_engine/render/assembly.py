"""The authored ``assembly_impact`` entry: the single-group special case.

An authored assembly is one object with no sustained contact, so its plan is
the degenerate group: one member, one bank, and each event drives the port it
names. The group renderer owns the pressure, the empty second bank and the
once-per-clip direct radiation; this module only names that case at the
dispatch table.

One difference stays on purpose: this entry renders its modes and no direct
term, which is the pressure it has always stated. An authored assembly names
one body's faces, so the direct terms have no second contact to be coherent
with; the entry that gives them to every group is the one that retires the
two-bank skeleton.
"""
from __future__ import annotations


class AssemblyMixin:
    """Mechanism entry point for ``assembly_impact`` observations."""

    def _render_assembly_impact(self, obs):
        """Render the spec as its one degenerate group, modes alone."""
        return self._render_group_impact(obs, direct=False)
