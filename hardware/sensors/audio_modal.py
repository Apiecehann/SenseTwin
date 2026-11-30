"""Sample-clocked modal vibration, with state isolated per environment (docs/04-hardware §17)."""
from __future__ import annotations

import math
import torch


class ModalStream:
    """One object's modal basis, independent excitation/state for each environment.

    Frequencies are Hz, decay coefficients are inverse seconds. Excitation is an
    uncalibrated signed modal coefficient; returned audio has no automatic gain.
    """

    def __init__(self, frequencies, damping, *, sample_rate=44100, num_envs=1, device="cpu"):
        self.sample_rate, self.num_envs = int(sample_rate), int(num_envs)
        self.frequencies = torch.as_tensor(frequencies, dtype=torch.float32, device=device).flatten()
        self.damping = torch.as_tensor(damping, dtype=torch.float32, device=device).flatten()
        if self.sample_rate <= 0 or self.num_envs <= 0 or not len(self.frequencies):
            raise ValueError("positive sample rate, environment count and mode count required")
        if self.frequencies.shape != self.damping.shape:
            raise ValueError("frequency and damping shapes differ")
        if not torch.isfinite(self.frequencies).all() or not torch.isfinite(self.damping).all():
            raise ValueError("modal parameters must be finite")
        if torch.any(self.frequencies <= 0) or torch.any(self.frequencies >= self.sample_rate / 2) or torch.any(self.damping < 0):
            raise ValueError("frequencies must be below Nyquist and damping nonnegative")
        self.exponent = -self.damping + 2j * math.pi * self.frequencies
        self.state = torch.zeros((self.num_envs, len(self.frequencies)), dtype=torch.complex64, device=device)
        self.sample_cursor = 0
        self._bases = {}

    def reset(self, env_ids=None):
        """Clear ringing state; the shared simulation sample clock keeps advancing."""
        if env_ids is None:
            self.state.zero_()
        else:
            self.state[env_ids] = 0

    @torch.inference_mode()
    def render_batch(self, sample_count, gains):
        """One block-start excitation matrix [environment,mode], without per-env loops.

        A no-contact environment supplies a zero row. Use render(events=...) for
        impulses at different sample offsets within a block.
        """
        count = int(sample_count)
        if count <= 0 or count != sample_count:
            raise ValueError("sample count must be a positive integer")
        gain = torch.as_tensor(gains, dtype=torch.float32, device=self.state.device)
        if gain.shape != self.state.shape or not torch.isfinite(gain).all():
            raise ValueError("batch gains must be finite [environment,mode] coefficients")
        self.state += gain
        return self.render(count)

    @torch.inference_mode()
    def render(self, sample_count, events=()):
        """Return [environment,sample]; events are (sample_offset,env_id,modal_gains).

        Events must fall in this block. Samples before an event cannot depend on it.
        Input validation happens before advancing any state.
        """
        count = int(sample_count)
        if count <= 0 or count != sample_count:
            raise ValueError("sample count must be a positive integer")
        prepared = []
        for offset, env_id, gains in events:
            gain = torch.as_tensor(gains, dtype=torch.float32, device=self.state.device).flatten()
            if int(offset) != offset or not 0 <= offset < count:
                raise ValueError("event offset outside current block")
            if int(env_id) != env_id or not 0 <= env_id < self.num_envs:
                raise ValueError("invalid event environment")
            if gain.shape != self.frequencies.shape or not torch.isfinite(gain).all():
                raise ValueError("event gains must match finite modal coefficients")
            prepared.append((int(offset), int(env_id), gain))
        prepared.sort(key=lambda row: row[0])
        output = torch.empty((self.num_envs, count), dtype=torch.float32, device=self.state.device)
        cursor = 0

        def advance(end):
            nonlocal cursor
            width = end - cursor
            if width:
                if width not in self._bases:
                    if len(self._bases) >= 8:
                        self._bases.clear()
                    t = torch.arange(width, device=self.state.device) / self.sample_rate
                    self._bases[width] = (torch.exp(self.exponent[:, None] * t),
                                         torch.exp(self.exponent * (width / self.sample_rate)))
                basis, advance_factor = self._bases[width]
                output[:, cursor:end] = (self.state @ basis).imag
                self.state *= advance_factor
                cursor = end

        for offset, env_id, gains in prepared:
            advance(offset)
            self.state[env_id] += gains
        advance(count)
        self.sample_cursor += count
        return output
