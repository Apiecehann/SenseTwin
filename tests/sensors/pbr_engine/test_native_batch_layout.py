"""Check every Python ctypes descriptor against the authoritative C header."""
from pathlib import Path
import re

import ctypes as C
import pytest

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi

ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "sensetwin/sensors/audio/pbr_engine/native/job_abi.h"
BLOCK = re.compile(r"typedef struct (\w+) \{(.*?)\} \1;", re.S)
FIELD = re.compile(
    r"^\s*((?:const )?\w+\s*\*?)\s*(\w+(?:,\s*\w+)*);$", re.M)
TYPES = {
    "double": C.c_double, "int32_t": C.c_int32, "uint64_t": C.c_uint64,
    "const double *": abi.DoublePtr, "double *": abi.DoublePtr,
    "const int32_t *": abi.Int32Ptr, "int32_t *": abi.Int32Ptr,
    "PbrJobData": abi.PbrJobData,
}
SIZES = {
    "PbrPreparePulsesJob": 40, "PbrImpactJob": 176,
    "PbrPulseBankJob": 112, "PbrContinuousBankJob": 72,
    "PbrForcedAudioJob": 104, "PbrModalEnergyJob": 88,
    "PbrForcedEnergyJob": 104, "PbrForcedSummaryJob": 80,
    "PbrForcedCheckpointsJob": 104, "PbrForcedSparseSummaryJob": 104,
    "PbrFluidJob": 184, "PbrSharedWorkJob": 64,
    "PbrLugreJob": 144, "PbrMovingDistanceJob": 104,
    "PbrStringJob": 48, "PbrStringsJob": 56,
    "PbrPortWorkJob": 80, "PbrPortIntervalJob": 80,
    "PbrReconstructionJob": 40,
    "PbrLinearIntervalJob": 120, "PbrNonlinearIntervalJob": 128,
    "PbrNumericJob": 48, "PbrJob": 200, "PbrBatchOptions": 8,
}


def _fields(body):
    return [(" ".join(decl.split()), field.strip())
            for decl, names in FIELD.findall(body)
            for field in names.split(",")]


def _declarations():
    text = HEADER.read_text(encoding="utf-8") + "\n"
    text += (HEADER.parent / "pbr_moving_job.h").read_text(encoding="utf-8")
    text += (HEADER.parent / "pbr_shared_job.h").read_text(encoding="utf-8")
    text += (HEADER.parent / "reconstruction_job.h").read_text()
    text += (HEADER.parent / "string_job.h").read_text(encoding="utf-8")
    text += (HEADER.parent / "sdt_descriptors.h").read_text()
    return {name: _fields(body) for name, body in BLOCK.findall(text)}


def _layout(fields):
    """Independent natural-alignment calculation, without using ctypes."""
    offsets, size, alignment = {}, 0, 1
    for declaration, name in fields:
        ctype = TYPES[declaration]
        align = C.alignment(ctype)
        size = (size + align - 1) // align * align
        offsets[name] = size
        size += C.sizeof(ctype)
        alignment = max(alignment, align)
    size = (size + alignment - 1) // alignment * alignment
    return offsets, size, alignment


@pytest.mark.parametrize("name,size", SIZES.items())
def test_structure_layout_matches_header(name, size):
    fields = _declarations()[name]
    expected_offsets, expected_size, expected_align = _layout(fields)
    ctype = getattr(abi, name)
    assert C.sizeof(ctype) == expected_size == size
    assert C.alignment(ctype) == expected_align
    assert [field for field, _ in ctype._fields_] == [
        field for _, field in fields]
    for declaration, field in fields:
        expected_type = TYPES[declaration]
        assert dict(ctype._fields_)[field] is expected_type
        assert getattr(ctype, field).offset == expected_offsets[field]


def test_union_layout_matches_header():
    declarations = _declarations()
    union = re.search(
        r"typedef union PbrJobData \{(.*?)\} PbrJobData;",
        HEADER.read_text(encoding="utf-8"), re.S)[1]
    members = re.findall(r"(\w+) (\w+);", union)
    assert [name for name, _ in abi.PbrJobData._fields_] == [
        name for _, name in members]
    for type_name, name in members:
        offsets, size, align = _layout(declarations[type_name])
        member = getattr(abi.PbrJobData, name)
        assert member.offset == 0
        assert member.size == size == SIZES[type_name]
        assert C.alignment(abi.PbrJobData) == align
    assert C.sizeof(abi.PbrJobData) == max(
        SIZES[type_name] for type_name, _ in members)
    assert C.sizeof(abi.PbrJob) == C.sizeof(abi.PbrJobData) + 16
    assert abi.PbrJob.data.offset == 16


def test_job_kind_values_and_fixed_parallelism_match_header():
    text = HEADER.read_text(encoding="utf-8")
    names = re.findall(r"(PBR_JOB_\w+) = (\d+)", text)
    expected = {name.removeprefix("PBR_JOB_"): int(value)
                for name, value in names}
    assert {kind.name: int(kind) for kind in abi.PbrJobKind} == expected
    fixed = re.search(r"#define PBR_FIXED_PARALLELISM (\d+)", text)[1]
    assert abi.PBR_FIXED_PARALLELISM == int(fixed) == 8
    assert abi.PbrBatchOptions.parallelism.offset == 0


def test_fixed_parallelism_assertion_rejects_header_drift(monkeypatch):
    monkeypatch.setattr(abi, "PBR_FIXED_PARALLELISM", 7)
    with pytest.raises(AssertionError, match="fixed P=8"):
        abi._assert_fixed_parallelism()
