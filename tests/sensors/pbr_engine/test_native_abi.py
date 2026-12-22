"""Lock job codes, payload names and descriptor sizes to the C ABI."""

import ctypes as C
from pathlib import Path
import re

import pytest

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi

ROOT = Path(__file__).resolve().parents[3]
ABI_HEADER = ROOT / "sensetwin/sensors/audio/pbr_engine/native/job_abi.h"
EXPECTED_KINDS = (
    ("PREPARE_IMPACT_PULSES", 0), ("IMPACT", 1), ("PULSE_BANK", 2),
    ("CONTINUOUS_BANK", 3), ("FORCED_AUDIO", 4), ("MODAL_ENERGY", 5),
    ("FORCED_ENERGY", 6), ("FORCED_SUMMARY", 7),
    ("FORCED_CHECKPOINTS", 8), ("SDT_FLUID", 9), ("SDT_LUGRE", 10),
    ("FORCED_SPARSE_SUMMARY", 11), ("MOVING_DISTANCE", 12),
    ("SHARED_WORK", 13),
    ("PORT_WORK", 15), ("PORT_INTERVAL", 16),
    ("RECONSTRUCTION", 17), ("LINEAR_INTERVAL", 18),
    ("NONLINEAR_INTERVAL", 19),
    ("NUMERIC", 21), ("KIND_COUNT", 22))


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
    for kind in tuple(abi.PbrJobKind)[:-1]:
        job = abi.make_job(kind)
        payload = getattr(job.data, abi._PAYLOAD_NAMES[kind])
        assert job.kind == kind and isinstance(payload, C.Structure)


@pytest.mark.parametrize("kind", [14, 20])
def test_retired_job_codes_are_invalid(kind):
    with pytest.raises(ValueError):
        abi.make_job(kind)


def test_payload_names_match_native_union():
    block = _header_block("typedef union PbrJobData {")
    native = tuple(re.findall(r"Pbr\w+Job\s+(\w+);", block))
    fields = abi.PbrJobData._fields_
    assert tuple(name for name, _kind in fields) == native
    kinds = tuple(abi.PbrJobKind)[:-1]
    assert tuple(abi._PAYLOAD_NAMES[kind] for kind in kinds) == tuple(
        "prepare_pulses impact pulse_bank continuous_bank forced_audio "
        "modal_energy forced_energy forced_summary forced_checkpoints fluid "
        "lugre forced_sparse_summary moving_distance shared_work "
        "port_work port_interval reconstruction "
        "linear_interval nonlinear_interval numeric".split())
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
