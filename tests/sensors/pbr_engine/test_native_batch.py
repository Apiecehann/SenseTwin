"""Focused NativeBatch lifetime, error and fresh-D1 integration tests."""
import ctypes as C
import os
from pathlib import Path
import re
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
from sensetwin.sensors.audio.pbr_engine.render import renderer

ROOT = Path(__file__).resolve().parents[3]
ABI_HEADER = ROOT / "sensetwin/sensors/audio/pbr_engine/native/job_abi.h"
EXPECTED_KINDS = (
    ("PREPARE_IMPACT_PULSES", 0), ("IMPACT", 1), ("PULSE_BANK", 2),
    ("CONTINUOUS_BANK", 3), ("FORCED_AUDIO", 4), ("MODAL_ENERGY", 5),
    ("FORCED_ENERGY", 6), ("FORCED_SUMMARY", 7),
    ("FORCED_CHECKPOINTS", 8), ("SDT_FLUID", 9), ("SDT_LUGRE", 10),
    ("FORCED_SPARSE_SUMMARY", 11), ("MOVING_DISTANCE", 12),
    ("SHARED_WORK", 13), ("KIND_COUNT", 14))
CANDIDATES = (
    (Path(os.environ["PBR_NATIVE_LIB"]),)
    if os.environ.get("PBR_NATIVE_LIB") else ()
) + (
    ROOT / "build/native/Release/pbr_principled.dll",
    ROOT / "build/native-tbb-d7/Release/pbr_principled.dll",
    ROOT / "build/native-serial-d7/Release/pbr_principled.dll",
    ROOT / "build/native-sdt-stub-d7/Release/pbr_principled.dll",
)


class FakeExport:
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, *args):
        return self.callback(*args)


def _batch(result=0, statuses=()):
    def run(jobs, count, options, output):
        assert isinstance(options._obj, abi.PbrBatchOptions)
        assert options._obj.parallelism == 8
        assert options._obj.abi_version == abi.PBR_JOB_ABI_VERSION
        assert len(jobs) == count
        for index, status in enumerate(statuses):
            output[index] = status
        return result

    return abi.NativeBatch(SimpleNamespace(sdt_pbr_run_jobs=FakeExport(run)))


def _empty_prepare_job():
    return abi.make_job(abi.PbrJobKind.PREPARE_IMPACT_PULSES,
                        n_events=0, pulse_stride=0, n_samples=1)


def _header_block(marker):
    text = ABI_HEADER.read_text(encoding="utf-8")
    return text.split(marker, 1)[1].split("}", 1)[0]


def test_job_kind_enum_matches_native_header():
    block = _header_block("typedef enum PbrJobKind {")
    native = re.findall(r"PBR_JOB_(\w+)\s*=\s*(\d+)", block)
    entries = tuple((name, int(value)) for name, value in native)
    assert entries == EXPECTED_KINDS
    assert tuple((kind.name, int(kind))
                 for kind in abi.PbrJobKind) == EXPECTED_KINDS
    for kind in range(14):
        job = abi.make_job(kind)
        payload = getattr(job.data, abi._PAYLOAD_NAMES[kind])
        assert job.kind == kind and isinstance(payload, C.Structure)


def test_payload_names_match_native_union():
    block = _header_block("typedef union PbrJobData {")
    native = tuple(re.findall(r"Pbr\w+Job\s+(\w+);", block))
    fields = abi.PbrJobData._fields_
    assert tuple(name for name, _kind in fields) == native
    assert tuple(abi._PAYLOAD_NAMES[kind] for kind in range(14)) == tuple(
        "prepare_pulses impact pulse_bank continuous_bank forced_audio "
        "modal_energy forced_energy forced_summary forced_checkpoints fluid "
        "lugre forced_sparse_summary moving_distance shared_work".split())
    assert all(getattr(abi.PbrJobData, name).offset == 0 for name in native)


def test_sparse_payload_and_job_layout_match_native_header():
    block = _header_block("typedef struct PbrForcedSparseSummaryJob {")
    native = []
    for declaration in block.split(";")[:-1]:
        name = declaration.split()[-1].lstrip("*")
        native_type = declaration.strip()[:-len(name)].strip()
        kind = {"const double *": abi.DoublePtr, "double *": abi.DoublePtr,
                "const int32_t *": abi.Int32Ptr,
                "int32_t": C.c_int32}[native_type]
        native.append((name, kind))
    assert abi.PbrForcedSparseSummaryJob._fields_ == native
    assert (C.sizeof(abi.PbrJob), C.sizeof(abi.PbrJobData)) == (200, 184)
    assert (abi.PbrJob.kind.offset, abi.PbrJob.sample_rate.offset,
            abi.PbrJob.data.offset) == (0, 8, 16)


def _sparse_fields():
    return dict(
        modes=np.arange(4, dtype=np.float64).reshape(1, 4), n_modes=1,
        quad=np.array([0.1]), allowance_tracks=None,
        initial_q=None, initial_v=None, radiation_resistance=np.array([0.2]),
        forcing_tracks=np.ones((1, 3)),
        interval_offsets=np.array([2, 8], dtype=np.int64),
        interval_lengths=np.array([2, 1], dtype=np.int64),
        out_summary=np.zeros(10), n_intervals=2, n_drive_samples=3,
        tail_samples=5)


def test_sparse_make_job_fields_owners_and_round_trip():
    job = abi.make_job(11, sample_rate=24.0, **_sparse_fields())
    payload = job.data.forced_sparse_summary
    assert isinstance(payload, abi.PbrForcedSparseSummaryJob)
    assert job.kind == 11 and job.sample_rate == 24.0
    assert not payload.initial_q and not payload.initial_v
    assert (payload.n_intervals, payload.n_drive_samples,
            payload.tail_samples) == (2, 3, 5)
    np.testing.assert_array_equal(
        np.ctypeslib.as_array(payload.interval_offsets, shape=(2,)), [2, 8])
    np.testing.assert_array_equal(
        np.ctypeslib.as_array(payload.interval_lengths, shape=(2,)), [2, 1])
    assert {str(owner.dtype) for owner in job._owners} == {"int32", "float64"}
    copied = abi.PbrForcedSparseSummaryJob.from_buffer_copy(job.data)
    restored = abi.make_job(11, payload=copied)
    assert C.string_at(C.byref(restored.data), C.sizeof(copied)) == (
        C.string_at(C.byref(job.data), C.sizeof(copied)))
    def run(jobs, count, options, output):
        actual = jobs[0].data.forced_sparse_summary
        assert np.ctypeslib.as_array(
            actual.interval_offsets, shape=(2,)).tolist() == [2, 8]
        output[0] = 0
        return 0

    native = abi.NativeBatch(SimpleNamespace(sdt_pbr_run_jobs=FakeExport(run)))
    np.testing.assert_array_equal(
        native.run([restored], owners=job._owners), [0])


def test_empty_batch_is_a_synchronous_success():
    batch = _batch()
    statuses = batch.run([])
    assert statuses.dtype == np.int32
    assert statuses.shape == (0,)


def test_invalid_descriptor_and_batch_fail_before_native_call(monkeypatch):
    batch = _batch()
    with pytest.raises(TypeError, match="PbrJob descriptors"):
        batch.run([object()])
    with pytest.raises(ValueError, match="not a job kind"):
        abi.make_job(abi.PbrJobKind.KIND_COUNT)
    with pytest.raises(ValueError, match="Unknown"):
        abi.make_job(abi.PbrJobKind.IMPACT, unknown=1)
    monkeypatch.setattr(abi, "PBR_FIXED_PARALLELISM", 7)
    with pytest.raises(AssertionError, match="fixed P=8"):
        abi.NativeBatch(SimpleNamespace(
            sdt_pbr_run_jobs=FakeExport(lambda *args: 0)))


@pytest.mark.parametrize("code,error,message", [
    (-1, ValueError, "rejected input"),
    (-2, RuntimeError, "failed with code -2"),
    (-3, RuntimeError, "failed with code -3"),
    (-4, RuntimeError, "failed with code -4"),
    (-99, RuntimeError, "failed with code -99"),
])
def test_batch_return_status_mapping(code, error, message):
    with pytest.raises(error, match=message):
        _batch(result=code).run([_empty_prepare_job()])


@pytest.mark.parametrize("statuses,error,message", [
    ((-1,), ValueError, "job 0 rejected input"),
    ((0, -2), RuntimeError, "job 1 failed with code -2"),
    ((0, -3), RuntimeError, "job 1 failed with code -3"),
    ((0, -4), RuntimeError, "job 1 failed with code -4"),
    ((0, -99), RuntimeError, "job 1 failed with code -99"),
])
def test_descriptor_status_mapping(statuses, error, message):
    jobs = [_empty_prepare_job() for _ in statuses]
    with pytest.raises(error, match=message):
        _batch(statuses=statuses).run(jobs)


def test_owner_lifetime_and_no_batch_pointer_retention():
    values = np.array([1.0, 2.0])
    reference = weakref.ref(values)
    job = abi.make_job(abi.PbrJobKind.IMPACT, modes_a=values, n_modes_a=0)
    pointer = job.data.impact.modes_a
    seen = []

    def run(jobs, count, options, output):
        seen.append(C.cast(jobs[0].data.impact.modes_a,
                           C.POINTER(C.c_double))[0])
        assert reference() is not None
        output[0] = 0
        return 0

    batch = abi.NativeBatch(SimpleNamespace(sdt_pbr_run_jobs=FakeExport(run)))
    del values
    np.testing.assert_array_equal(batch.run([job]), [0])
    assert seen == [1.0]
    assert set(vars(batch)) == {"sdt_so", "_run_jobs", "parallelism", "_lock"}
    del pointer, job
    assert reference() is None


def test_explicit_call_owners_cover_external_descriptors():
    values = np.array([3.0])
    reference = weakref.ref(values)
    job = abi.make_job(abi.PbrJobKind.IMPACT, modes_a=values, n_modes_a=0)
    owner = values
    job._owners = []

    def run(jobs, count, options, output):
        assert reference() is not None
        assert C.cast(jobs[0].data.impact.modes_a,
                      C.POINTER(C.c_double))[0] == 3.0
        output[0] = 0
        return 0

    batch = abi.NativeBatch(SimpleNamespace(sdt_pbr_run_jobs=FakeExport(run)))
    del values
    batch.run([job], owners=(owner,))
    del owner, job
    assert reference() is None


def test_checkpoint_arrays_use_int32_and_outputs_stay_float64():
    checkpoints = np.array([0, 10], dtype=np.int64)
    job = abi.make_job(abi.PbrJobKind.FORCED_CHECKPOINTS,
                       checkpoints=checkpoints, out_summary=np.zeros(10))
    checkpoints_owner, summary_owner = job._owners
    assert checkpoints_owner.dtype == np.int32
    assert summary_owner.dtype == np.float64


def test_renderer_requires_generic_batch_abi(monkeypatch):
    library = SimpleNamespace()
    monkeypatch.setattr(renderer.C, "CDLL", lambda path: library)
    with pytest.raises(AttributeError, match="sdt_pbr_run_jobs"):
        renderer.PBRPhysicalRenderer(object(), Path("invalid.dll"))


def test_renderer_binds_only_generic_batch_abi(monkeypatch):
    library = SimpleNamespace(sdt_pbr_run_jobs=FakeExport(lambda *args: 0))
    monkeypatch.setattr(renderer.C, "CDLL", lambda path: library)
    instance = renderer.PBRPhysicalRenderer(object(), Path("fresh.dll"))
    assert isinstance(instance.native_batch, abi.NativeBatch)
    assert instance.native_batch.sdt_so is library
    assert set(vars(library)) <= {
        "sdt_pbr_run_jobs", "argtypes", "restype"}


@pytest.fixture(params=CANDIDATES, ids=lambda path: path.parent.parent.name)
def native_path(request):
    path = request.param
    if path is None or not path.is_file():
        pytest.skip("fresh D2 native library not available")
    return path


def _pulse_inputs():
    events = np.array([[0.0, 0.5, 0.1, 1.0e6, 0.0, 1.0e-4]])
    return events, np.full((1, 512), np.nan), np.full((1, 512), np.nan)


def test_generic_pulse_job_matches_independent_oracle(native_path):
    from reference_kernel import ReferenceSymbol

    library = C.CDLL(str(native_path))
    batch = abi.NativeBatch(library)
    events, pulses, derivatives = _pulse_inputs()
    job = abi.make_job(
        abi.PbrJobKind.PREPARE_IMPACT_PULSES, events=events, n_events=1,
        out_pulses=pulses, out_derivatives=derivatives, pulse_stride=512,
        n_samples=2048)
    np.testing.assert_array_equal(batch.run([job]), [0])
    reference = abi.NativeBatch(ReferenceSymbol())
    expected_p = np.zeros((1, 512))
    expected_d = np.zeros((1, 512))
    reference.run([abi.make_job(
        abi.PbrJobKind.PREPARE_IMPACT_PULSES, events=events, n_events=1,
        out_pulses=expected_p, out_derivatives=expected_d, pulse_stride=512,
        n_samples=2048)])
    for actual, expected in ((pulses, expected_p),
                             (derivatives, expected_d)):
        scale = max(float(np.nanmax(np.abs(expected))), 1e-30)
        np.testing.assert_allclose(actual, expected, rtol=1e-9,
                                   atol=scale * 1e-9)
