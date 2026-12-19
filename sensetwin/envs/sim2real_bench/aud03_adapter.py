"""Bind measured A03 evidence and replay the original solved drives."""

from dataclasses import asdict
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Drive, Mark, Reference, require,
)

from .aud03_acoustics import Calibration, Measurement, Mixer, Response
from .aud03_points import Inventory, Point, bind, contacts
from .strict_recording import WIDTH


def _write(file, value):
    line = json.dumps(value, allow_nan=False, separators=(",", ":"))
    file.write(line.encode() + b"\n")


def _header(model, calibration):
    fields = dict(vars(calibration))
    del fields["measurements"]
    fields["references"] = list(map(asdict, calibration.references))
    fields["paths"] = list(map(asdict, calibration.paths))
    return [asdict(model), fields]


class FillDrive:
    kind = "fill"

    def __init__(self, model, calibration, publish, count):
        self.calibration = calibration
        self.mixer = Mixer(model, calibration)
        self.publish = publish
        self.count = count
        self.index = 0
        self.data = BytesIO()
        self.file = GzipFile(fileobj=self.data, mode="wb", compresslevel=1)
        _write(self.file, _header(model, calibration))

    def capture(self, summary):
        p = bind(summary, self.index, self.count)
        self.advance(p)

    def advance(self, points):
        frame = []
        model = self.mixer.model
        for point in contacts(model, self.mixer.groups, points, self.index):
            measured = self.calibration.measurements(point.identity)
            self.mixer.admit(point, measured)
            frame.append((vars(point), vars(measured)))
        _write(self.file, frame)
        self.publish(SimpleNamespace(
            start_sample=self.index * WIDTH,
            pressure_pa=self.mixer.render(),
        ))
        self.index += 1

    def finish(self, samples):
        require(self.index * WIDTH == samples, "missing fill frames")
        self.file.close()
        payload = self.data.getvalue()
        return payload, sha256(payload).hexdigest()


def _reference(row):
    row["marks"] = tuple(Mark(**m) for m in row["marks"])
    row["drive"] = Drive(**row["drive"])
    return Reference(**row)


def _restore(header):
    model, data = header
    data["references"] = tuple(map(_reference, data["references"]))
    data["paths"] = tuple(Response(**p) for p in data["paths"])
    return Mixer(Inventory(**model), Calibration(**data, measurements=None))


def replay_fill(payload, digest, samples, reference):
    require(sha256(payload).hexdigest() == digest, "fill checksum mismatch")
    with GzipFile(fileobj=BytesIO(payload), mode="rb") as file:
        mixer = _restore(json.loads(file.readline()))
        require(mixer.calibration.reference == reference,
                "wrong fill calibration")
        for line in file:
            for point, loss in json.loads(line):
                mixer.admit(Point(**point), Measurement(**loss))
            yield mixer.render()
        require(mixer.stop == samples, "missing fill frames")


def bind_fill(env, calibration, publish):
    require(isinstance(calibration, Calibration),
            "supply independent losses, grain and bead calibration "
            "and measured receiver paths")
    require(callable(calibration.measurements), "missing independent losses")
    require(env.num_envs == 1, "single A03 world required")
    require(env._automatic_contact_runtime is None,
            "use dedicated A03 point capture")
    recorder = env._automatic_contact_recorder
    require(getattr(recorder, "capture_substeps", False),
            "missing A03 solver points")
    model = Inventory(recorder.body_labels, recorder._shape_body_cpu)
    count = env.cfg.sim.physics.num_substeps * env.cfg.decimation
    return FillDrive(model, calibration, publish, count)
