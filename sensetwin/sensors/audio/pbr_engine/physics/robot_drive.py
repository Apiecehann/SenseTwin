"""Identify one device's internal force at a joint, SI units."""

from dataclasses import dataclass, field

import numpy as np

from .exterior import require, real_array


def vector(values, shape):
    data = real_array(values)
    require(data.shape == shape, "incomplete robot evidence")
    return data


def reference(value):
    require(isinstance(value, str) and value.strip(), "missing reference")


@dataclass(frozen=True)
class Device:
    serial: str
    joint: int  # distal row of an adjacent body pair
    mount: str
    geometry_ref: str
    pole_pairs: int
    teeth: int
    pitch_radius_m: float
    balls: int
    ball_to_pitch: float
    contact_angle_rad: float

    def __post_init__(self):
        for name in (self.serial, self.mount, self.geometry_ref):
            reference(name)
        require(type(self.joint) is int and self.joint >= 0, "bad joint")
        self._geometry()

    def _geometry(self):
        for count in (self.pole_pairs, self.teeth, self.balls):
            require(type(count) is int and count > 0, "invalid geometry")
        require(0 < self.pitch_radius_m < np.inf, "invalid radius")
        require(0 < self.ball_to_pitch < 1, "bad diameter ratio")
        require(0 <= self.contact_angle_rad <= np.pi / 2, "invalid angle")

    @property
    def orders(self):
        ratio = self.ball_to_pitch * np.cos(self.contact_angle_rad)
        return 2 * self.pole_pairs, self.teeth, self.balls * (1 - ratio) / 2


@dataclass(frozen=True)
class Sample:
    device: Device
    powered: bool
    speed_rad_s: float
    rotor_rad: float
    carrier_hz: float
    carrier_rad: float
    current_a: float  # fundamental amplitude
    ripple_a: float  # carrier amplitude, fundamental excluded
    torque_nm: float
    radial_n: float

    def check(self):
        require(type(self.powered) is bool, "missing power state")
        data = real_array((self.carrier_hz, self.current_a, self.ripple_a,
                           self.radial_n))
        require(min(data) >= 0, "invalid drive amplitude")
        real_array((self.speed_rad_s, self.rotor_rad, self.carrier_rad,
                    self.torque_nm))
        if not self.powered:
            require(not any(data[:3]), "unpowered electrical drive")
        if self.ripple_a:
            require(self.carrier_hz > 0, "missing carrier")

    def predictors(self):
        """One force basis per mechanism at interval midpoint."""
        self.check()
        em, gear, race = self.device.orders
        moving = self.speed_rad_s != 0
        mesh = self.torque_nm / self.device.pitch_radius_m
        cross = 2 * self.current_a * self.ripple_a
        return real_array((
            moving * self.current_a**2 * np.cos(em * self.rotor_rad),
            cross * np.cos(self.carrier_rad),
            moving * mesh * np.cos(gear * self.rotor_rad),
            moving * self.radial_n * np.cos(race * self.rotor_rad),
        ))

    def check_rate(self, dt):
        peak = max(self.device.orders) * abs(self.speed_rad_s)
        hz = max(peak / (2 * np.pi), self.carrier_hz)
        require(hz * dt < .5, "unresolved drive order")


@dataclass(frozen=True)
class Calibration:
    source: str
    samples: tuple[Sample, ...]
    force_n: tuple[float, ...]
    synthetic: bool
    gains: tuple[float, ...] = field(init=False)
    rms_error_n: float = field(init=False)

    @property
    def device(self):
        return self.samples[0].device

    @classmethod
    def identify(cls, source, samples, force_n, *, synthetic):
        """Fit measured force on the distal seat along the drive axis."""
        return cls(source, tuple(samples), tuple(force_n), synthetic)

    def __post_init__(self):
        reference(self.source)
        require(type(self.synthetic) is bool, "missing evidence class")
        rows = self.samples
        require(len(rows) > 4, "insufficient force observations")
        device = rows[0].device
        require(all(s.device == device for s in rows), "mixed devices")
        x = real_array([s.predictors() for s in rows])
        y = vector(self.force_n, (len(rows),))
        scale = np.linalg.norm(x, axis=0)
        require(min(scale) > 0, "unobserved mechanism")
        fit, _, rank, _ = np.linalg.lstsq(x / scale, y, rcond=1e-8)
        require(rank == 4, "ambiguous calibration")
        gains = fit / scale
        rms = np.sqrt(np.mean((x @ gains - y)**2))
        object.__setattr__(self, "gains", tuple(vector(gains, (4,))))
        object.__setattr__(self, "rms_error_n", float(rms))

    def forces(self, sample, dt_s):
        require(self.device == sample.device, "device mismatch")
        reference(self.source)
        values = sample.predictors()
        sample.check_rate(dt_s)
        return vector(values * self.gains, (4,))


@dataclass(frozen=True)
class Motor:
    sample: Sample
    calibration: Calibration
    axis_world: tuple[float, float, float]
    available_j: float  # residual vibration allowance this interval

    def project(self, axes, mount, dt, benchmark):
        device = self.sample.device
        require(device.mount == mount, "mount mismatch")
        require(isinstance(self.calibration, Calibration), "missing fit")
        require(benchmark or self.calibration.synthetic is False,
                "synthetic fit on real device")
        require(0 <= self.available_j < np.inf, "missing drive work")
        force = self.calibration.forces(self.sample, dt)
        direction = vector(self.axis_world, (3,))
        require(abs(direction @ direction - 1) < 1e-9, "bad axis")
        i = device.joint
        require(i + 1 < len(axes), "unknown seat")
        row = np.zeros(len(axes))
        row[i:i + 2] = (axes[i:i + 2] @ direction) * [1., -1.]
        return force[:, None] * row
