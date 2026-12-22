"""Sample Bench contact peaks and publish them to task callbacks."""

from functools import cached_property
from typing import Any

import torch

from .score_3d_view import contact_frame, peak_rows
from .benchmark_force_binding import ForceBinding


def _individual(values, env_id):
    return {
        key: float(column[env_id].item()) for key, column in values.items()
    }


def _publish(ctx, pairs, pads):
    ctx.pair_forces = pairs
    ctx.pad_forces = pads
    ctx.max_finger_force = max(pads.values(), default=0.0)


class _SamplingMixin:
    _invalid_contact: torch.Tensor | None = None
    _batch_peaks: torch.Tensor | None = None
    _columns: tuple = ((), ())

    @cached_property
    def _force_binding(self) -> ForceBinding:
        return ForceBinding()

    def _clear_contact_peaks(self):
        self._invalid_contact = None
        if self._batch_peaks is not None:
            self._set_peaks(torch.zeros_like(self._batch_peaks))
            return
        pairs = self._last_pair_forces.values()
        pads = self._last_pad_forces.values()
        for values in (*pairs, *pads):
            values.zero_()

    def _set_peaks(self, peaks):
        self._batch_peaks = peaks
        pairs, pads = self._columns
        columns = iter(peaks.unbind(1))
        self._last_pair_forces.update(zip(pairs, columns))
        self._last_pad_forces.update(zip(pads, columns))

    def _batch_enabled(self) -> bool:
        return (
            getattr(self.cfg, "benchmark_batch_normal_forces", True)
            and self.pair_monitors.keys() == self._last_pair_forces.keys()
            and self.pad_monitors.keys() == self._last_pad_forces.keys()
        )

    def _read_contact_peaks(self) -> None:
        batch = self._force_binding.select(
            self._batch_enabled(),
            self.pair_monitors,
            self.pad_monitors,
        )
        if batch is None:
            self._batch_peaks = None
            self._read_monitor_peaks(
                self.pair_monitors, self._last_pair_forces
            )
            self._read_monitor_peaks(
                self.pad_monitors, self._last_pad_forces
            )
            return
        columns = tuple(self.pair_monitors), tuple(self.pad_monitors)
        if self._batch_peaks is None or columns != self._columns:
            self._columns = columns
            self._batch_peaks = self._gather_peaks()
        sample = self._sample_batch(batch)
        self._set_peaks(torch.maximum(self._batch_peaks, sample))

    def _sample_batch(self, batch):
        if self._invalid_contact is None:
            self._invalid_contact = self._batch_peaks.new_zeros(
                1, dtype=torch.float32
            )
        sample = torch.nan_to_num(batch.read_deferred(self._invalid_contact))
        # Native batches sum absolute projections into zeroed storage.
        if self._force_binding.path == "batch":
            return sample
        return sample.clamp_min_(0.0)

    def _checked_rows(self, peaks, contact=None):
        flag = self._invalid_contact
        if flag is None:
            return peaks.tolist()
        rows, invalid = peak_rows(contact, peaks, flag)
        self._check_contact(invalid)
        return rows

    @staticmethod
    def _check_contact(invalid):
        if invalid:
            raise IndexError("Newton contact shape or world out of range")

    def _check_pending_contact(self):
        if self._invalid_contact is not None:
            self._check_contact(self._invalid_contact.item())
            self._invalid_contact = None

    def _gather_peaks(self):
        # A callback may have changed monitor order or restored native reads.
        pairs, pads = self._columns
        values = [self._last_pair_forces[key] for key in pairs]
        values.extend(self._last_pad_forces[key] for key in pads)
        return torch.stack(values, dim=1)

    def _read_monitor_peaks(
        self,
        monitors: dict[str, Any],
        target: dict[str, torch.Tensor],
    ) -> None:
        for name, monitor in monitors.items():
            values = torch.nan_to_num(monitor.read()).clamp_min(0.0)
            target[name] = torch.maximum(target[name], values)

    @contact_frame()
    def _contact_callbacks(self, sub):
        rows = None
        for state in self._episodes:
            if state.active:
                rows = self._dispatch_contact(state.context, sub, rows)

    def _dispatch_contact(self, ctx, sub, rows):
        if ctx.collision_gate is not None:
            ctx.collision_gate.contacts(ctx.step_idx)
        tracker = vars(ctx).get("_tracker")
        contact = getattr(tracker, "contact", None)
        if (ctx.on_contact_substep, contact) == (None, None):
            return rows
        return self._contact_callback(ctx, sub, rows, contact)

    def _contact_callback(self, ctx, sub, rows, contact):
        if self._batch_peaks is None:
            self._check_pending_contact()
            pairs = _individual(self._last_pair_forces, ctx.env_id)
        else:
            names = self._columns[0]
            if rows is None:
                peaks = self._batch_peaks[:, :len(names)]
                rows = self._checked_rows(peaks, contact)
            pairs = zip(names, rows[ctx.env_id])
        ctx.pair_forces.update(pairs)
        self._notify_contacts(ctx, sub, contact)
        return rows

    def _notify_contacts(self, ctx, sub, contact):
        time = ctx.time_s + (sub + 1) * self.cfg.sim.dt
        for callback in (contact, ctx.on_contact_substep):
            if callback is not None:
                callback(ctx, time)

    def _sync_context_forces(self) -> None:
        if self._batch_peaks is None:
            self._check_pending_contact()
            self._sync_individual()
            return
        pairs, pads = self._columns
        rows = self._checked_rows(self._batch_peaks)
        for state, row in zip(self._episodes, rows, strict=True):
            _publish(
                state.context,
                dict(zip(pairs, row)),
                dict(zip(pads, row[len(pairs):])),
            )

    def _sync_individual(self):
        for env_id, state in enumerate(self._episodes):
            _publish(
                state.context,
                _individual(self._last_pair_forces, env_id),
                _individual(self._last_pad_forces, env_id),
            )
