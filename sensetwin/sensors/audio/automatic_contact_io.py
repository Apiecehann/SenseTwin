"""Portable, pickle-free IO for offline automatic-contact evidence."""
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from .automatic_contact_io_manifest import (
    batch_values, cfg_from_values, manifest, policy_from_values,
)
from .automatic_contact_io_rows import batches_from_manifest, rows
from .automatic_contact_io_schema import SCHEMA_VERSION, WIDTHS
from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS, UNITS,
)
from .automatic_contact_io_validation import (
    validate_artifact_arrays, validate_artifact_data,
)
from .automatic_contact_model import (
    AutomaticContactPolicy, PairAcousticSummary, PairImpactRun,
)


@dataclass(frozen=True)
class AutomaticContactArtifact:
    cfg: AutomaticContactCfg
    batches: tuple[object, ...]
    manifest: dict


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


def save_automatic_contacts(cfg, batches, path) -> None:
    batches = tuple(batches)
    if not isinstance(cfg, AutomaticContactCfg):
        raise ValueError("automatic-contact cfg must be AutomaticContactCfg")
    capacity(cfg, batches)
    arrays = {name: rows(batches, name) for name in WIDTHS}
    payload = BytesIO()
    np.savez_compressed(payload, **arrays)
    with ZipFile(Path(path), "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(
            manifest(cfg, batches), sort_keys=True))
        archive.writestr("arrays.npz", payload.getvalue())


def load_automatic_contacts(path) -> AutomaticContactArtifact:
    with ZipFile(path) as archive:
        manifest_data = json.loads(archive.read("manifest.json"))
        if manifest_data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported automatic-contact schema_version")
        with np.load(BytesIO(archive.read("arrays.npz")),
                     allow_pickle=False) as payload:
            try:
                arrays = {name: payload[name] for name in WIDTHS}
            except KeyError as error:
                raise ValueError(
                    "artifact numeric array is missing") from error
    validate_artifact_arrays(manifest_data, arrays)
    cfg = cfg_from_values(manifest_data["cfg"])
    batches = batches_from_manifest(manifest_data, arrays)
    validate_artifact_data(manifest_data, arrays, batches)
    manifest_data["policy"] = policy_from_values(manifest_data["policy"])
    return AutomaticContactArtifact(cfg, batches, manifest_data)


def capacity(cfg, batches):
    for batch in batches:
        batch_capacity(cfg, batch)


def batch_capacity(cfg, batch):
    if len(batch.pair_summaries) > cfg.summary_capacity:
        raise ValueError("pair summary count exceeds summary_capacity")
    if len(batch.pair_impact_runs) > cfg.impact_run_capacity:
        raise ValueError("impact run count exceeds impact_run_capacity")
