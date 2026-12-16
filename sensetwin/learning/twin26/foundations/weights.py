"""Read and validate checkpoint tensors produced by upstream workers."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

WEIGHT_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".npz",
)


_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _collect_torch_tensors(obj: Any, out: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_torch_tensors(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_torch_tensors(v, out)


def _validate_loadable_weight_file(fpath: Path) -> tuple[int, int]:
    """Structurally parses & validates a weight artifact, returning `(num_tensors, total_params)`.

    Rejects arbitrary fake bytes, truncated files, empty dicts, or NaN/Inf tensors!
    """
    suf = fpath.suffix.lower()
    fsize = int(fpath.stat().st_size)
    if suf == ".safetensors":
        if fsize < 16:
            raise RuntimeError(f"Invalid .safetensors file {fpath} (size {fsize} < 16 bytes)")
        with open(fpath, "rb") as rf:
            hdr_len = int(struct.unpack("<Q", rf.read(8))[0])
            if hdr_len <= 0 or hdr_len > min(64 * 1024 * 1024, fsize - 8):
                raise RuntimeError(f"Corrupt .safetensors header length {hdr_len} in {fpath}")
            hdr_doc = json.loads(rf.read(hdr_len).decode("utf-8"))
            payload_base = 8 + hdr_len
            payload_size = fsize - payload_base
            tensor_entries = {k: v for k, v in hdr_doc.items() if k != "__metadata__"}
            if not tensor_entries:
                raise RuntimeError(f".safetensors file {fpath} contains zero tensor entries")
            total_numel = 0
            spans: list[tuple[int, int, str, str]] = []
            for tname, meta in tensor_entries.items():
                dt = str(meta["dtype"])
                if dt not in _SAFETENSORS_DTYPE_BYTES:
                    raise RuntimeError(f"Unsupported safetensors dtype {dt!r} for {tname} in {fpath}")
                shape = [int(d) for d in meta["shape"]]
                if any(d < 0 for d in shape):
                    raise RuntimeError(f"Negative shape {shape} for {tname} in {fpath}")
                numel = int(math.prod(shape)) if shape else 1
                start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                expected_bytes = numel * _SAFETENSORS_DTYPE_BYTES[dt]
                if start_off < 0 or end_off > payload_size or (end_off - start_off) != expected_bytes:
                    raise RuntimeError(
                        f"Corrupt safetensors data_offsets {[start_off, end_off]} vs {expected_bytes}B for {tname}"
                    )
                spans.append((start_off, end_off, tname, dt))
                total_numel += numel

            # Enforce non-overlapping contiguous payload coverage [0, payload_size)
            spans.sort(key=lambda item: (item[0], item[1]))
            cursor = 0
            for start_off, end_off, tname, _dt in spans:
                if start_off < cursor:
                    raise RuntimeError(
                        f"Overlapping safetensors data_offsets at [{start_off}, {end_off}) for {tname} (cursor={cursor})"
                    )
                if start_off != cursor:
                    raise RuntimeError(
                        f"Non-contiguous safetensors gap [{cursor}, {start_off}) before {tname} in {fpath}"
                    )
                cursor = end_off
            if cursor != payload_size:
                raise RuntimeError(
                    f"Safetensors payload trailing bytes mismatch in {fpath}: covered {cursor}B != payload {payload_size}B"
                )

            # Stream-check finiteness across EVERY floating-point dtype (F16, BF16, F32, F64, F8_E4M3, F8_E5M2) in 4 MB chunks
            chunk_cap = 1 << 22  # 4 MiB aligned to 8 bytes
            for start_off, end_off, tname, dt in spans:
                if dt not in ("F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2") or end_off <= start_off:
                    continue
                rf.seek(payload_base + start_off)
                rem = end_off - start_off
                while rem > 0:
                    step_b = min(chunk_cap, rem)
                    buf = rf.read(step_b)
                    if len(buf) != step_b:
                        raise RuntimeError(f"Unexpected EOF reading safetensors tensor {tname} in {fpath}")
                    rem -= step_b
                    if dt == "F32":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f4"))).all())
                    elif dt == "F64":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f8"))).all())
                    elif dt == "F16":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f2"))).all())
                    elif dt == "BF16":
                        u16 = np.frombuffer(buf, dtype=np.dtype("<u2"))
                        ok = bool(((u16 & 0x7F80) != 0x7F80).all())
                    elif dt == "F8_E5M2":
                        u8 = np.frombuffer(buf, dtype=np.uint8)
                        ok = bool(((u8 & 0x7C) != 0x7C).all())
                    else:  # F8_E4M3 (NaN is S.1111.111 = 0x7F / 0xFF)
                        u8 = np.frombuffer(buf, dtype=np.uint8)
                        ok = bool(((u8 & 0x7F) != 0x7F).all())
                    if not ok:
                        raise RuntimeError(f"Non-finite ({dt}) NaN/Inf values in safetensors tensor {tname} ({fpath})")

            if total_numel <= 0:
                raise RuntimeError(f".safetensors file {fpath} has zero parameters")
            return len(tensor_entries), total_numel

    if suf == ".npz":
        with np.load(fpath, allow_pickle=False) as archive:
            keys = list(archive.files)
            if not keys:
                raise RuntimeError(f".npz weight archive {fpath} contains zero arrays")
            total_numel = 0
            for k in keys:
                arr = np.asarray(archive[k])
                if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite values in .npz tensor {k} ({fpath})")
                total_numel += int(arr.size)
            if total_numel <= 0:
                raise RuntimeError(f".npz weight archive {fpath} has zero parameters")
            return len(keys), total_numel

    # PyTorch checkpoint formats (.pt, .pth, .ckpt, .bin)
    loaded = torch.load(fpath, map_location="cpu", weights_only=False)
    tensors: list[torch.Tensor] = []
    _collect_torch_tensors(loaded, tensors)
    total_numel = sum(int(t.numel()) for t in tensors)
    if not tensors or total_numel <= 0:
        raise RuntimeError(f"Checkpoint {fpath} deserialized zero PyTorch parameter tensors")
    for t in tensors:
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise RuntimeError(f"Checkpoint {fpath} contains non-finite PyTorch tensor values")
    return len(tensors), total_numel


def verify_upstream_checkpoint_dir(
    ckpt_dir: str | Path,
    *,
    min_mtime_epoch: float | None = None,
) -> dict[str, Any]:
    """Deserializes & verifies fresh loadable upstream weight artifacts under `ckpt_dir` and records SHA-256 digests."""
    cdir = Path(ckpt_dir)
    if not cdir.is_dir():
        raise RuntimeError(
            f"External upstream checkpoint directory {cdir} does not exist — refusing publication_eligible=True"
        )
    verified: list[dict[str, Any]] = []
    for fpath in sorted(cdir.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in WEIGHT_ARTIFACT_SUFFIXES:
            continue
        stat = fpath.stat()
        sz = int(stat.st_size)
        if sz <= 0:
            continue
        if min_mtime_epoch is not None and float(stat.st_mtime) < (float(min_mtime_epoch) - 1.0):
            raise RuntimeError(
                f"Stale upstream weight file {fpath} (mtime={stat.st_mtime:.2f} < launch={min_mtime_epoch:.2f}) "
                "— refusing stale pre-existing weights"
            )
        try:
            num_tensors, num_params = _validate_loadable_weight_file(fpath)
        except Exception as exc:
            raise RuntimeError(f"Corrupt or unloadable upstream weight artifact {fpath}: {exc}") from exc

        h = hashlib.sha256()
        with open(fpath, "rb") as rf:
            while True:
                blk = rf.read(1 << 20)
                if not blk:
                    break
                h.update(blk)
        verified.append(
            {
                "relative_path": fpath.relative_to(cdir).as_posix(),
                "size_bytes": sz,
                "num_tensors": num_tensors,
                "num_params": num_params,
                "sha256": h.hexdigest(),
            }
        )
    if not verified:
        raise RuntimeError(
            f"External upstream training produced ZERO non-empty loadable weight files ({WEIGHT_ARTIFACT_SUFFIXES}) "
            f"under {cdir} — refusing publication_eligible=True"
        )
    bundle_h = hashlib.sha256()
    for entry in verified:
        bundle_h.update(f"{entry['relative_path']}:{entry['sha256']}\n".encode("utf-8"))
    manifest = {
        "schema_version": "twin26.upstream_weights.v2",
        "checkpoint_dir": str(cdir.resolve()),
        "num_weight_files": len(verified),
        "total_params": sum(int(e["num_params"]) for e in verified),
        "bundle_sha256": bundle_h.hexdigest(),
        "weight_files": verified,
    }
    (cdir / "upstream_weights_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest
