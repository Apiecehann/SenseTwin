"""Bind A03 solver evidence and replay the original solved drives."""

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
from .empirical_a03 import EMPIRICAL, Empirical, ImpactMixer
from .strict_recording import WIDTH


def _mixer(model, calibration):
    if isinstance(calibration, Empirical):
        return ImpactMixer(model, calibration)
    return Mixer(model, calibration)


def _loss(calibration, point):
    if isinstance(calibration, Empirical):
        return None
    return calibration.measurements(point.identity)


def _event(point, measured):
    return vars(point), vars(measured) if measured else None


def _restore_loss(loss):
    return Measurement(**loss) if loss is not None else None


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

    def __init__(self, model, calibration, publish, count, retain=True):
        self.calibration = calibration
        self.mixer = _mixer(model, calibration)
        self.publish = publish
        self.count = count
        self.index = 0
        self.file = None
        if not retain:
            return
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
            measured = _loss(self.calibration, point)
            self.mixer.admit(point, measured)
            if self.file is not None:
                frame.append(_event(point, measured))
        self._write_frame(frame)
        self.publish(SimpleNamespace(
            start_sample=self.index * WIDTH,
            pressure_pa=self.mixer.render(),
        ))
        self.index += 1

    def _write_frame(self, frame):
        if self.file is not None:
            _write(self.file, frame)

    def complete(self, samples):
        require(self.index * WIDTH == samples, "missing fill frames")

    def finish(self, samples):
        self.complete(samples)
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
    empirical = data["reference"] in EMPIRICAL
    kind = Empirical if empirical else Calibration
    return _mixer(Inventory(**model), kind(**data, measurements=None))


def replay_fill(payload, digest, samples, reference):
    require(sha256(payload).hexdigest() == digest, "fill checksum mismatch")
    with GzipFile(fileobj=BytesIO(payload), mode="rb") as file:
        mixer = _restore(json.loads(file.readline()))
        require(mixer.calibration.reference == reference,
                "wrong fill calibration")
        for line in file:
            for point, loss in json.loads(line):
                mixer.admit(Point(**point), _restore_loss(loss))
            yield mixer.render()
        require(mixer.stop == samples, "missing fill frames")


def bind_fill(env, calibration, publish, *, retain=True):
    require(isinstance(calibration, Calibration),
            "supply independent losses, grain and bead calibration "
            "and measured receiver paths")
    if not isinstance(calibration, Empirical):
        require(calibration.reference not in EMPIRICAL,
                "reserved reference")
        require(callable(calibration.measurements),
                "missing independent losses")
    require(env.num_envs == 1, "single A03 world required")
    require(env._automatic_contact_runtime is None,
            "use dedicated A03 point capture")
    recorder = env._automatic_contact_recorder
    require(getattr(recorder, "capture_substeps", False),
            "missing A03 solver points")
    model = Inventory(recorder.body_labels, recorder._shape_body_cpu)
    count = env.cfg.sim.physics.num_substeps * env.cfg.decimation
    return FillDrive(model, calibration, publish, count, retain)
