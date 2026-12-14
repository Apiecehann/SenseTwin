"""Validation helpers for portable automatic-contact artifact data."""
from __future__ import annotations

import numpy as np

from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS, SCHEMA_VERSION,
    UNITS, WIDTHS,
)
from .automatic_contact_io_validation_evidence import (
    batches as _batches_evidence,
)

_BASE_UNITS = {"time": "s", "length": "m", "force": "N", "torque": "N.m"}


def validate_artifact_data(manifest, arrays, batches) -> None:
    """Validate restored numeric rows against their v4 manifest."""
    manifest_contract(manifest)
    arrays_contract(manifest, arrays)
    _batches_evidence(manifest, arrays, batches)


def validate_artifact_arrays(manifest, arrays) -> None:
    """Validate v4 array widths and values before reconstruction."""
    manifest_contract(manifest)
    arrays_contract(manifest, arrays)


def manifest_contract(manifest):
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported automatic-contact schema_version")
    keys = {"cfg", "batches", "policy", "missing", "units",
            "time_semantics", "world_semantics", "array_widths",
            "array_keys", "row_counts", "pair_summary_units",
            "pair_impact_run_units"}
    if not keys <= manifest.keys():
        raise ValueError("automatic-contact manifest is incomplete")
    semantics(manifest)


def semantics(manifest):
    times = {"batch_time": "control_end", "duration": "sampling_interval"}
    if manifest["units"] != UNITS or manifest["time_semantics"] != times:
        raise ValueError("unsupported automatic-contact semantics")
    schemas(manifest)


def schemas(manifest):
    expected = {
        "array_widths": (WIDTHS, "array widths"),
        "array_keys": (ARRAY_KEYS, "array keys"),
        "pair_summary_units": (PAIR_SUMMARY_UNITS, "pair-summary units"),
        "pair_impact_run_units": (PAIR_IMPACT_RUN_UNITS, "impact-run units"),
    }
    for name, (value, label) in expected.items():
        if manifest[name] != value:
            raise ValueError(f"unsupported automatic-contact {label}")


def arrays_contract(manifest, arrays):
    if set(arrays) != set(WIDTHS):
        raise ValueError("artifact numeric array is missing or unexpected")
    for name, width in WIDTHS.items():
        array_contract(name, arrays[name], width)
    row_counts(manifest, arrays)


def row_counts(manifest, arrays):
    counts = {name: len(arrays[name]) for name in WIDTHS}
    if manifest["row_counts"] != counts:
        raise ValueError("artifact row counts disagree")


def array_contract(name, array, width):
    array_width(name, array, width)
    array_values(name, array)
    array_indices(name, array)


def array_width(name, array, width):
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} has invalid array width")


def array_values(name, array):
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")


def array_indices(name, array):
    indices = indices_for(name, array)
    if not np.equal(indices, np.floor(indices)).all():
        raise ValueError("artifact indices must be integers")


def indices_for(name, array):
    selectors = {
        "pair_summaries": lambda values: values[:, :10],
        "pair_impact_runs": lambda values: np.column_stack(
            (values[:, :5], values[:, 14:15])),
        "contacts": lambda values: np.column_stack(
            (values[:, 0], values[:, 1], values[:, 4], values[:, 5:9])),
    }
    return selectors.get(name, lambda values: values[:, :3])(array)
