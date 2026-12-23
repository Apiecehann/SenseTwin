"""Advance one Bench control interval and collect contact forces."""

from __future__ import annotations

from typing import Any

import torch

from .audio_intervals import control_frame
from .audio_lifecycle import ContactAudioLifecycle
from .benchmark_sampling import _SamplingMixin
from .benchmark_scoring import after_control, before_control


class ControlAdvance(ContactAudioLifecycle, _SamplingMixin):
    """Complete the pending audio interval before advancing physics again."""

    def advance(self, *, render: bool = False) -> dict[str, Any]:
        """Advances one control step after a controller wrote targets."""
        if not self._retry_strict_audio():
            if not self._retry_audio():
                self._advance_control(render)
            self._sync_context_forces()
            self._post_physics()
            self._publish_strict_audio()
        after_control(self._episodes)

        return {
            "pair_forces": self._last_pair_forces,
            "pad_forces": self._last_pad_forces,
        }

    def _advance_control(self, render):
        before_control(self._episodes)
        self.prepare_automatic_contacts()
        self.scene.write_data_to_sim()
        self._clear_contact_peaks()
        with control_frame(self):
            self._advance_physics(
                int(self.cfg.decimation), render=render, sample_contacts=True
            )
        self.capture_automatic_contacts()

    def _post_physics(self):
        for state in self._episodes:
            if state.active:
                self._finish_context(state.context)

    def _finish_context(self, ctx):
        if ctx.collision_gate is not None:
            ctx.collision_gate.sample(ctx.step_idx, ctx.phase)
        if ctx.on_post_physics is not None:
            ctx.on_post_physics(ctx)

    def settle(self, steps: int = 8, *, render: bool = False) -> None:
        """Settles the current worlds through the shared physics core."""
        self._advance_physics(int(steps), render=render)

    def contact_forces(self) -> dict[str, dict[str, torch.Tensor]]:
        """Returns the latest pair and pad force batches."""
        return {
            "pair": self._last_pair_forces,
            "pad": self._last_pad_forces,
        }

    def contact_force_per_env(self) -> torch.Tensor:
        """Returns peak resolved contact force per environment."""
        totals = torch.zeros(self.num_envs, device=self.device)
        for values in self._last_pair_forces.values():
            totals = torch.maximum(totals, values)
        for values in self._last_pad_forces.values():
            totals = torch.maximum(totals, values)
        return totals

    def _sample_contacts(self, sub):
        self._read_contact_peaks()
        self._contact_callbacks(sub)
