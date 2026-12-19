"""Streaming pickle-free IO for offline automatic-contact evidence."""
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZIP_STORED

import numpy as np

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from .automatic_contact_io_manifest import (
    batch_values, cfg_from_values, manifest, policy_from_values,
)
from .automatic_contact_io_rows import rows
from .automatic_contact_io_schema import (
    SCHEMA_VERSION, WIDTHS,
)
from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS, UNITS,
)
from .automatic_contact_model import (
    AutomaticContactPolicy, PairAcousticSummary, PairImpactRun,
)
from .automatic_contact_io_reader import AutomaticContactReader


@dataclass(frozen=True)
class AutomaticContactArtifact:
    cfg: AutomaticContactCfg
    batches: tuple[object, ...]
    manifest: dict
    substep_path: str | None = None


@dataclass(frozen=True)
class AutomaticContactBatch:
    sample_index: int
    capture_sequence: int
    time_s: float
    duration_s: float
    contacts: tuple
    contact_body_poses: tuple
    event_body_poses: tuple
    shape_labels: dict
    body_labels: dict
    shape_body: dict
    shape_world: dict
    body_world: dict
    dropped_samples: int = 0
    pair_summaries: tuple = ()
    pair_impact_runs: tuple = ()
    member_motion: object = None
    substep_forces: object | None = None
    contact_points: dict[str, np.ndarray] | None = None


def save_automatic_contacts(cfg, batches, path) -> None:
    if not isinstance(cfg, AutomaticContactCfg):
        raise ValueError("automatic-contact cfg must be AutomaticContactCfg")
    save_v6(cfg, batches, path)


def open_automatic_contacts(path) -> AutomaticContactReader:
    """Open lazy bounded replay for current archives."""
    return AutomaticContactReader(path)


def capacity(cfg, batches):
    for batch in batches:
        batch_capacity(cfg, batch)


def batch_capacity(cfg, batch):
    if len(batch.pair_summaries) > cfg.summary_capacity:
        raise ValueError("pair summary count exceeds summary_capacity")
    if len(batch.pair_impact_runs) > cfg.impact_run_capacity:
        raise ValueError("impact run count exceeds impact_run_capacity")


def save_v6(cfg, batches_factory, path, *,
            source_observation_hash=None, point_writer=None) -> None:
    """Write v6 in three sequential passes with O(batch) peak memory."""
    from .automatic_contact_io_manifest_stream import ManifestAccumulator

    if not callable(batches_factory):
        sequence = batches_factory
        batches_factory = lambda: iter(sequence)
    counts = ManifestAccumulator(cfg, source_observation_hash)
    from .automatic_contact_point_io import write_points

    present = False
    for batch in batches_factory():
        present |= getattr(batch, "contact_points", None) is not None
        counts.accept(batch)
        batch_capacity(cfg, batch)
    _write_arrays(cfg, batches_factory, Path(path), counts.header())
    header = counts.header()
    write_points(path, batches_factory, header, point_writer, present)
    _write_v6_manifest(batches_factory, Path(path), header)


def _write_arrays(cfg, batches_factory, path, header):
    from .automatic_contact_io_zip import NestedZipWriter

    with ZipFile(path, "w", ZIP_STORED) as archive:
        with archive.open("arrays.npz", "w", force_zip64=True) as nested:
            writer = NestedZipWriter(nested)
            for name, width in WIDTHS.items():
                writer.append(name + ".npy", lambda stream, name=name:
                              _write_npy(stream, cfg, batches_factory,
                                         header, name))
            writer.close()


def _write_npy(stream, cfg, batches_factory, header, name):
    np.lib.format.write_array_header_1_0(stream, {
        "descr": np.dtype(np.float64).str,
        "fortran_order": False,
        "shape": (header["row_counts"][name], WIDTHS[name]),
    })
    for batch in batches_factory():
        capacity(cfg, (batch,))
        encoded = rows((batch,), name).reshape(-1, WIDTHS[name])
        stream.write(encoded.tobytes())


def _write_v6_manifest(batches_factory, path, header):
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        with archive.open("manifest.json", "w") as stream:
            stream.write(b"{")
            for index, (key, value) in enumerate(header.items()):
                stream.write(_json_prefix(index, key, value))
            stream.write(b',"batches":[')
            _write_batch_items(stream, batches_factory)
            stream.write(b"]}")


def _write_batch_items(stream, batches_factory):
    for index, item in enumerate(_batch_items(batches_factory)):
        if index:
            stream.write(b",")
        stream.write(json.dumps(item).encode("utf-8"))


def _json_prefix(index, key, value):
    prefix = "" if index == 0 else ","
    return (prefix + json.dumps(key) + ":" + json.dumps(
        value, sort_keys=True)).encode("utf-8")


def _batch_items(batches_factory):
    for batch in batches_factory():
        yield batch_values(batch)
