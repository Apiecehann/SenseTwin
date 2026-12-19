"""Advance one Bench control interval and collect contact forces."""

from __future__ import annotations

from typing import Any

import torch

from .audio_lifecycle import ContactAudioLifecycle


class ControlAdvance(ContactAudioLifecycle):
    """Complete the pending audio interval before advancing physics again."""

    def advance(self, *, render: bool = False) -> dict[str, Any]:
        """Advances one control step after a controller wrote targets."""
        if not self._retry_audio():
            self._advance_control(render)
        self._sync_context_forces()
        self._post_physics()

        return {
            "pair_forces": self._last_pair_forces,
            "pad_forces": self._last_pad_forces,
        }

    def _advance_control(self, render):
        self.prepare_automatic_contacts()
        self.scene.write_data_to_sim()
        for values in self._last_pair_forces.values():
            values.zero_()
        for values in self._last_pad_forces.values():
            values.zero_()
        self._advance_physics(
            int(self.cfg.decimation), render=render, sample_contacts=True
        )
        self.capture_automatic_contacts()

    def _post_physics(self):
        for state in self._episodes:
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
        for state in self._episodes:
            self._sample_context(state.context, sub)

    def _sample_context(self, ctx, sub):
        if ctx.collision_gate is not None:
            ctx.collision_gate.contacts(ctx.step_idx)
        if ctx.on_contact_substep is None:
            return
        ctx.pair_forces.update({
            name: float(values[ctx.env_id].item())
            for name, values in self._last_pair_forces.items()
        })
        ctx.on_contact_substep(ctx, ctx.time_s + (sub + 1) * self.cfg.sim.dt)

    def _read_contact_peaks(self) -> None:
        self._read_monitor_peaks(
            self.pair_monitors,
            self._last_pair_forces,
        )
        self._read_monitor_peaks(
            self.pad_monitors,
            self._last_pad_forces,
        )

    def _read_monitor_peaks(
        self,
        monitors: dict[str, Any],
        target: dict[str, torch.Tensor],
    ) -> None:
        for name, monitor in monitors.items():
            values = torch.nan_to_num(monitor.read()).clamp_min(0.0)
            target[name] = torch.maximum(target[name], values)

    def _sync_context_forces(self) -> None:
        for env_id, state in enumerate(self._episodes):
            state.context.pair_forces = {
                name: float(values[env_id].item())
                for name, values in self._last_pair_forces.items()
            }

            state.context.pad_forces = {
                name: float(values[env_id].item())
                for name, values in self._last_pad_forces.items()
            }
            state.context.max_finger_force = max(
                state.context.pad_forces.values(), default=0.0)
