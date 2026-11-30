"""Stepwise cup-action -> MPM state -> generated audio (docs/02-tasks §16)."""
from __future__ import annotations

import time
import numpy as np

from sensetwin.sensors.audio.audio_pouring import PouringAudio
from sensetwin.envs.pour_audio.fluid import PourFluid


class PourAudioEnv:
    """A direct Newton experiment with named observations and causal block timing."""

    def __init__(self, *, seed=7, device="cuda:0", physics_hz=240,
                 sample_rate=48000, voxel_size=.01):
        if physics_hz <= 0 or sample_rate <= 0 or sample_rate % physics_hz:
            raise ValueError("sample rate must be a positive multiple of physics rate")
        if not np.isfinite(voxel_size) or not .004 <= voxel_size <= .015:
            raise ValueError("voxel size must be between .004 and .015 m")
        self.seed, self.device = seed, device
        self.physics_hz, self.sample_rate, self.voxel_size = physics_hz, sample_rate, voxel_size
        self.reset()

    def reset(self):
        self.fluid = PourFluid(device=self.device, dt=1/self.physics_hz, voxel_size=self.voxel_size, seed=self.seed)
        self.audio = PouringAudio(sample_rate=self.sample_rate)
        self.rng = np.random.default_rng(self.seed)
        self.radius_bins = self.rng.integers(0, len(self.audio.radii), self.fluid.source_count)
        self.received = np.zeros(self.fluid.source_count, dtype=bool)
        self.previous_velocity = self.fluid.state.particle_qd.numpy()[:self.fluid.source_count]
        self.pending = []
        self.steps = 0
        self.physics_wall_s = self.audio_wall_s = 0.
        self.arrival_history = []
        return self.fluid.state.particle_q.numpy()

    def step(self, angle_rad):
        # Validate action before consuming the pending acoustic state.
        if not np.isfinite(angle_rad) or not 0 <= angle_rad <= np.pi:
            raise ValueError("cup angle must be finite and in [0, pi] radians")
        start_sample = self.audio.stream.sample_cursor
        tick = time.perf_counter()
        block = self.audio.stream.render(self.sample_rate//self.physics_hz, self.pending)[0].numpy()
        self.audio_wall_s += time.perf_counter()-tick
        tick = time.perf_counter()
        positions, velocities = self.fluid.step(angle_rad)
        self.physics_wall_s += time.perf_counter()-tick
        if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
            raise RuntimeError("MPM produced a nonfinite state")
        self.steps += 1
        time_s = self.steps/self.physics_hz
        source = positions[:self.fluid.source_count]
        inside = np.all(np.abs(source[:, :2]-self.fluid.receiver_center) < self.fluid.receiver_half, axis=1)
        area = float(4*np.prod(self.fluid.receiver_half))
        surface = (self.fluid.pool_count+int(self.received.sum()))*self.fluid.particle_volume/area
        # Sub-grid surface band includes one particle radius. Arrival velocity is
        # measured before collision decelerates the incident liquid.
        crossing = inside & (source[:, 2] < surface+self.voxel_size/2) & ~self.received
        ids = np.flatnonzero(crossing)
        downward_speed = np.maximum(0., -self.previous_velocity[ids, 2])
        energies = .5*self.fluid.particle_mass*downward_speed**2
        self.received[ids] = True
        gains = self.audio.gains(self.radius_bins[ids], energies)
        self.pending = [(0, 0, gains)] if np.any(gains) else []
        for particle_id, energy in zip(ids, energies):
            self.arrival_history.append(dict(time_s=time_s, particle_id=int(particle_id),
                incident_energy_j=float(energy), radius_m=float(self.audio.radii[self.radius_bins[particle_id]]),
                position_m=source[particle_id].tolist()))
        self.previous_velocity = velocities[:self.fluid.source_count].copy()
        return dict(audio=block, audio_start_sample=start_sample, time_s=time_s,
                    particle_position_m=positions, particle_velocity_m_s=velocities,
                    cup_pose=self.fluid.state.body_q.numpy()[self.fluid.cup],
                    received_ml=float(self.received.sum()*self.fluid.particle_volume*1e6),
                    new_arrivals=len(ids), surface_height_m=surface)
