"""Test-only materialization of bounded replay readers."""
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactArtifact
from sensetwin.sensors.audio.automatic_contact_io import open_automatic_contacts
from sensetwin.sensors.audio.automatic_contact_io import capacity
from sensetwin.sensors.audio.automatic_contact_io_manifest import manifest
from sensetwin.sensors.audio.automatic_contact_io_rows import rows
from sensetwin.sensors.audio.automatic_contact_io_schema import (
    V4_PAIR_IMPACT_RUN_UNITS, V4_WIDTHS,
)


def load_automatic_contacts(path):
    reader = open_automatic_contacts(path)
    return AutomaticContactArtifact(
        reader.cfg, tuple(reader.iter_batches()), reader.manifest)


def save_automatic_contacts_v4(cfg, batches, path) -> None:
    """Write a small bounded v4 replay fixture without a production API."""
    batches = tuple(batches)
    if len(batches) > 64:
        raise ValueError("v4 fixture exceeds bounded window capacity")
    capacity(cfg, batches)
    arrays = {name: rows(batches, name, V4_WIDTHS) for name in V4_WIDTHS}
    payload = BytesIO()
    np.savez_compressed(payload, **arrays)
    values = manifest(cfg, batches)
    values["schema_version"] = 4
    values["array_widths"] = V4_WIDTHS
    values["pair_impact_run_units"] = V4_PAIR_IMPACT_RUN_UNITS
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(values, sort_keys=True))
        archive.writestr("arrays.npz", payload.getvalue())
