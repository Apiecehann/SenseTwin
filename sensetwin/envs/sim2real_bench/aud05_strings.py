"""A05 substep boundaries for the coupled string and body recorder."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.exterior import Exterior
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import (
    LossSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    InstrumentGraph,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import Load
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import (
    Body,
    String,
    require,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_pick import Pick
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft,
    StringRecorder,
    shaft_rate,
)

from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)

from .aud05_sensing import blade_at, endpoint, node_frame

MISSING = (
    "Supply A05 Instrument measurements for the settled string bank, "
    "tension per shaft radian, blade, dry body, cavity, separate losses "
    "and exterior response at the installed receiver."
)


@dataclass(frozen=True)
class Instrument:
    """Settled preload includes the opening shaft position."""

    reference: str
    tension_n_rad: float
    body: Body
    strings: tuple[String, ...]
    pick: Pick
    cavities: tuple[Load, ...]
    exterior: Exterior
    sources: tuple[LossSource, ...]
    outward_trace: np.ndarray
    distances_m: np.ndarray
    direct_source_m: tuple[float, float, float] | None = None

    graph: InstrumentGraph | None = None

    def driven(self):
        required = vars(self).copy()
        required.pop("direct_source_m")
        required.pop("graph")
        require(all(v is not None for v in required.values()), MISSING)
        require(self.reference.strip(), MISSING)
        require(0 < self.tension_n_rad < math.inf, MISSING)
        require(0 <= self.pick.string < len(self.strings), MISSING)
        require(self.sources and self.cavities, MISSING)
        wire = self.strings[self.pick.string]
        wire.check(np.size(self.body.omega))
        return wire

    def recorder(self, tip, retain=True):
        engine = StringRecorder if retain else StringSession
        return engine(
            self.body,
            self.strings,
            self.pick,
            tip,
            exterior=self.exterior,
            sources=self.sources,
            outward_trace=self.outward_trace,
            distances_m=self.distances_m,
            cavities=self.cavities,
            **({"graph": self.graph} if retain else {}),
        )


def sample(time_s):
    x = time_s * SR
    require(abs(round(x) - x) < 1e-6, "unaligned A05 sample boundary")
    return round(x)


class Drive:
    """Only the selected shaft winds. All strings load the bridge."""

    def __init__(self, ctx, data, retain=True):
        require(isinstance(data, Instrument), MISSING)
        wire = data.driven()
        self.calibration = data
        self.frame = node_frame(data.pick.node / wire.spans)
        self.tip, self.zero = endpoint(ctx, self.frame)
        self.recorder = data.recorder(self.tip, retain)
        self.nut = np.zeros(len(data.strings))
        self.rate = shaft_rate(data.strings, data.pick, data.tension_n_rad)
        self.angles = [self.zero] if retain else None
        self.stride = None

    def capture(self, ctx, time_s, publish):
        publish(self.advance(ctx, time_s))

    def advance(self, ctx, time_s):
        start = self.recorder.position
        count = sample(time_s) - start
        require(count > 0, "nonconsecutive A05 boundary")
        require(self.stride in (None, count), "missing A05 physics step")
        return self.render([endpoint(ctx, self.frame)], count)

    def render(self, endpoints, count):
        nut, tip = self.nut, self.tip
        nuts, tips = [], []
        for next_tip, angle in endpoints:
            next_nut = (angle - self.zero) * self.rate
            nuts.append(np.linspace(nut, next_nut, count + 1)[1:])
            tips.append(np.linspace(tip, next_tip, count + 1)[1:])
            nut, tip = next_nut, next_tip
        block = self.recorder.render(
            self.recorder.position, np.vstack(nuts), np.vstack(tips),
        )
        self.stride = count
        if self.angles is not None:
            self.angles.extend(angle for _, angle in endpoints)
        self.nut, self.tip = nut, tip
        return block

    def complete(self, samples):
        require(samples > 0, "invalid episode size")
        require(self.recorder.position == samples, "incomplete string episode")

    def finish(self, expected_samples):
        model = self.calibration
        shaft = Shaft(model.reference, model.tension_n_rad,
                      np.asarray(self.angles, dtype=float), self.stride)
        return self.recorder.finish(expected_samples, shaft=shaft)


class FrameDrive(Drive):
    """Retain a frame of immutable pose evidence until observation."""

    steps = 8
    interval = SR // 240

    def __init__(self, ctx, data, retain=True):
        super().__init__(ctx, data, retain)
        pose = ctx.scene["plectrum"].data.root_link_pose_w.torch
        shaft = ctx.scene["ukulele"].data.joint_pos.torch
        dtype = torch.promote_types(pose.dtype, shaft.dtype)
        self.rows = pose.new_empty((self.steps, 8), dtype=dtype)
        self.used = 0
        self.pending = None

    def capture(self, ctx, time_s, publish):
        require(self.used < self.steps, "unpublished A05 frame")
        end = self.recorder.position + (self.used + 1) * self.interval
        require(sample(time_s) == end, "missing A05 physics step")
        pose = ctx.scene["plectrum"].data.root_link_pose_w.torch
        angle = ctx.scene["ukulele"].data.joint_pos.torch
        torch.cat((pose[0, :7].detach(), angle[0, :1].detach()),
                  out=self.rows[self.used])
        self.used += 1

    def endpoints(self):
        point, basis = self.frame
        rows = self.rows.cpu().numpy().astype(float)
        return [
            (basis @ (blade_at(row[:3], row[3:7]) - point), float(row[7]))
            for row in rows
        ]

    def flush(self, publish):
        require(self.used == self.steps, "missing receiver intervals")
        if self.pending is None:
            self.pending = self.render(self.endpoints(), self.interval)
        publish(self.pending)
        self.pending = None
        self.used = 0


def bind_frame(ctx, calibration, publish, *, retain=True):
    return _bind(ctx, calibration, publish, FrameDrive, retain)


def bind_strings(ctx, calibration, publish):
    """Bind once to the settled A05 context before the first command."""
    return _bind(ctx, calibration, publish, Drive)


def _bind(ctx, calibration, publish, factory, retain=True):
    require(ctx.time_s == 0, "bind A05 before stepping")
    require("string_audio" not in vars(ctx), "duplicate A05 binding")
    require(callable(publish), "supply an A05 block consumer")
    brake = ctx.on_contact_substep
    drive = factory(ctx, calibration, retain)
    require(callable(brake), "set up the A05 expert before binding")

    def capture(c, end_s):
        brake(c, end_s)
        drive.capture(c, end_s, publish)

    ctx.on_contact_substep = capture
    ctx.string_audio = drive
    return drive


def configure_strings(task, calibration, publish, archive):
    """Return an A05 collector task with per-attempt calibration."""
    require(
        task.task_id == "aud_05_bimanual_ukulele_tuning", "expected A05"
    )
    require(callable(calibration), MISSING)
    require(callable(archive), "supply an A05 evidence consumer")

    def start(ctx):
        bind_strings(ctx, calibration(ctx), publish)

    def factory(ctx):
        controller = task.controller_factory(ctx)
        first = controller.wps[0]
        require(first.on_enter is None, "A05 setup already configured")
        first.on_enter = start
        return controller

    def assess(ctx):
        count = sample(ctx.time_s + ctx.dt)
        payload, digest = ctx.string_audio.finish(count)
        archive(ctx, payload, digest, count)
        return task.check_success(ctx)

    return replace(task, controller_factory=factory, check_success=assess)
