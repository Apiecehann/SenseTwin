"""Preserve A04 solved increments and the microphone read at each frame."""

from copy import copy, deepcopy
from dataclasses import asdict
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from sensetwin.sensors.audio.automatic_contact_points import (
    require_lossless,
)
from sensetwin.sensors.audio.automatic_contact_runtime_substeps import (
    _bind_sequence,
)
from .audio_increment import _check_pairs, _clock, _encode, decode
from .audio_binding import BenchBinding
from .audio_ports import collider_inputs
from .audio_publication import (
    canonical, declarations, manifest_digest, require, stage,
)
from .audio_strike_evidence import model_inputs, pack, snapshot
from .audio_preview import MIC, SR

ARCHIVE = "bench_audio.zip"


def _header(env, preview):
    observer = env._contact_audio_observer
    meta = env.task.audio_meta
    name, = env.cfg.sensors.audio_observe
    steps = env.cfg.sim.physics.num_substeps * env.cfg.decimation
    runtime = getattr(env, "_automatic_contact_runtime", None)
    cfg = getattr(runtime, "cfg", None)
    return dict(
        version=3, mic=name, listener=MIC, solver_clock=True,
        solver_drive=True,
        cumulative=getattr(cfg, "capture_substeps", False),
        sample_rate=SR, mel_shape=preview.session.mel.patch.shape,
        mass_kg=meta.mass_kg, material=meta.material,
        observer_model=model_inputs(observer), advances=env.cfg.decimation,
        specs=observer.specs, substeps=steps,
        origin=preview.step * env.cfg.sim.dt,
        duration=env.cfg.sim.dt * env.cfg.decimation,
    )


def graph_inputs():
    from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
        resolve_si_material,
    )
    from .audio_solver import BLADE, PATTY, PLATE

    render = "../../sensors/audio/pbr_engine/render/"
    return dict(
        graph=declarations(
            "aud04_graph*.py", "audio_solver.py", render + "solved_modal.py",
            render + "modal_window.py", render + "surface_field.py",
        ),
        geometry=declarations("aud04_assets.py", "aud04_scene.py",
                              "tac_01_fragile_chip.py"),
        materials=[asdict(BLADE), asdict(PATTY), vars(PLATE)],
        priors=[repr(asdict(resolve_si_material(p.material)))
                for p in (BLADE, PATTY, PLATE)],
        seed=42, world=0,
    )


def _freeze(columns):
    for array in columns.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return columns


class LiveEvidence:
    """Retain a single solved interval until microphone publication."""

    def __init__(self, env, preview):
        self.header = _header(env, preview)
        self.rigid_work = getattr(env.task, 'rigid_work', 'off')
        self.cursor = BenchBinding(self.header, self.rigid_work)
        self.samples = []
        self.pending = None

    @property
    def index(self):
        return self.cursor.index

    def record(self, time_s, motion, contacts):
        self.samples.append(snapshot(time_s, motion, contacts))

    @property
    def start_s(self):
        return self.header["origin"] + self.index * self.header["duration"]

    def capture(self, env, summary, recording):
        if self.pending is not None or summary.substep_forces is None:
            raise RuntimeError("missing Bench read or solver evidence")
        batch = self._solver_batch(summary)
        batch.start = env._episodes[0].context.time_s
        batch.impacts = tuple(env._contact_audio_observer.events[0])
        if recording:
            batch.samples = _freeze(pack(self.samples, self.header))
        self.pending = batch

    def _sequence(self, summary):
        sequence = summary.last_sequence
        rows = summary.substep_forces.arrays
        if np.any(rows["sequence"] != sequence):
            raise ValueError("Bench pair capture sequence mismatch")
        if not self.header["cumulative"]:
            sequence += self.index * self.header["substeps"]
        return sequence

    def _solver_batch(self, summary):
        batch = _clock(self.header, self.index, self._sequence(summary))
        if abs(summary.time_s - self.start_s - batch.duration_s) > 1e-10:
            raise ValueError("Bench capture clock mismatch")
        forces = deepcopy(summary.substep_forces)
        batch.arrays = forces.arrays
        bound = _bind_sequence(
            forces, batch, None, self.index,
            self.header["substeps"])
        batch.contact_points = bound.contact_points
        _check_pairs(batch)
        _freeze(batch.arrays)
        _freeze(batch.contact_points)
        return batch

    def trial(self):
        cursor = copy(self.cursor)
        cursor.bind(self.pending)
        return cursor

    def commit(self, cursor):
        self.cursor = cursor
        self.samples.clear()
        self.pending = None


class AudioArchive(LiveEvidence):
    """Append validated frames before the live state becomes visible."""

    def __init__(self, env, output, outputs):
        super().__init__(env, env._preview_audio)
        self.header["task"] = env.task.task_id
        self.header["pair_order"] = list(self.header["specs"])
        spec = getattr(env._episodes[0].context, "ep_spec", None)
        self.header["episode_seed"] = int(getattr(spec, "seed", -1))
        self.header["colliders"] = collider_inputs(env._contact_audio_observer)
        self.ready = False
        self.digests = []
        self.header.update(graph_inputs())
        draft = outputs.enter_context(stage(output / ARCHIVE,
                                            lambda: self.ready))
        self.file = outputs.enter_context(ZipFile(draft, "w"))
        env._contact_audio_observer.record = self.record
        self.failed = False

    def write(self, pressure, patch, work):
        if self.failed:
            raise RuntimeError("Bench archive write failed, recapture")
        payload = _encode(self.pending, pressure, patch, work)
        recovered = decode(payload, self.header, self.index)
        require_lossless(self.pending, recovered)
        self._append(payload)
        self.digests.append(sha256(payload).hexdigest())

    def _append(self, payload):
        stream = self.file.fp
        offset = stream.tell()
        self.failed = True
        try:
            self.file.writestr(f"{self.index}.npz", payload)
        except Exception:
            self.failed = stream.tell() != offset
            if self.failed:
                raise RuntimeError("uncertain Bench archive, recapture")
            raise
        self.failed = False

    def verify(self, preview, sensed):
        name = self.header["mic"]
        patch = sensed[f"audio:{name}"]["values"][0, ..., 0]
        if not np.array_equal(patch, preview.session.mel.patch):
            raise ValueError("Bench microphone read differs from archive")

    def finish(self):
        if self.pending is not None or not self.index:
            raise RuntimeError("incomplete A04 capture")
        require(not self.ready, "already finished A04 archive")
        require(len(self.digests) == self.index, "invalid A04 coverage")
        header = dict(self.header, frames=self.index, hashes=self.digests)
        header["digest"] = manifest_digest(header)
        self.file.writestr("manifest.json", canonical(header))
        self.ready = True


def finish(env):
    preview = getattr(env, "_preview_audio", None)
    archive = getattr(preview, "archive", None)
    if archive:
        archive.finish()
    return archive if archive else getattr(preview, "wave", None)


def export(archive, output, state):
    if archive is not None:
        from .audio_replay import export_audio
        wave = archive if isinstance(archive, list) else None
        level = getattr(archive, "rigid_work", "off")
        export_audio(output, state.writer.frames, wave, rigid_work=level)
        state.video = "showcase.mp4"


def start(env, output, outputs, headless):
    if headless:
        return
    from .aud04_assets import TASK_ID
    if getattr(env.task, "task_id", None) == TASK_ID:
        _attach(env, output, outputs)


def _attach(env, output, outputs):
    if getattr(env, "_preview_audio", None) is None:
        raise RuntimeError("A04 requires online microphone reads")
    preview = env._preview_audio
    if getattr(env.task, "verify_a04_preview", False):
        preview.evidence = preview.archive = AudioArchive(env, output, outputs)
    else:
        preview.wave = []
