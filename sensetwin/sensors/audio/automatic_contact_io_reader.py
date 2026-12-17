"""Lazy v4/v5 automatic-contact artifact readers."""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace
import math
from zipfile import ZipFile

from .automatic_contact_io_manifest import cfg_from_values, policy_from_values
from .automatic_contact_io_reconstruct import batch_from_dict
from .automatic_contact_io_schema import WIDTHS
from .automatic_contact_io_schema import (
    ARRAY_KEYS, PAIR_IMPACT_RUN_UNITS, PAIR_SUMMARY_UNITS,
    V4_WIDTHS, V4_PAIR_IMPACT_RUN_UNITS,
)
from .automatic_contact_io_zip import NestedNpyReader
from .automatic_contact_io_manifest_reader import read_manifest, read_batches


class AutomaticContactReader:
    """Expose only a bounded sequential batch iterator and static metadata."""

    def __init__(self, path):
        self.path = Path(path)
        with ZipFile(self.path) as archive:
            self.manifest, self._batch_location = read_manifest(archive)
        self.manifest.pop("batches", None)
        version = self.manifest.get("schema_version")
        if version not in (4, 5):
            raise ValueError("unsupported automatic-contact schema_version")
        self.schema_version = version
        self._select_schema()
        self.cfg = cfg_from_values(self.manifest["cfg"])
        self.manifest["policy"] = policy_from_values(self.manifest["policy"])
        from .automatic_contact_substep_replay import (
            discover_substep_path, validate_substep_path,
        )
        self.substep_path = discover_substep_path(
            self.path, self.cfg.capture_substeps)
        if self.substep_path is not None:
            validate_substep_path(self.substep_path)

    def _select_schema(self):
        self.widths = WIDTHS if self.schema_version == 5 else V4_WIDTHS
        units = PAIR_IMPACT_RUN_UNITS if self.schema_version == 5 else (
            V4_PAIR_IMPACT_RUN_UNITS)
        _schema_value(self.manifest, "array_widths", self.widths,
                      "array widths")
        _schema_value(self.manifest, "array_keys", ARRAY_KEYS, "array keys")
        _schema_value(self.manifest, "pair_summary_units",
                      PAIR_SUMMARY_UNITS, "pair-summary units")
        _schema_value(self.manifest, "pair_impact_run_units", units,
                      "impact-run units")

    def iter_batches(self):
        """Reopen and scan ZIP/NPY members in order with bounded memory."""
        from .automatic_contact_substep_replay import SubstepReplayCursor

        sidecar = _sidecar_cursor(self.substep_path)
        try:
            with ZipFile(self.path) as archive:
                batches = read_batches(archive, self._batch_location)
                nested = NestedNpyReader(archive)
                cursors = {name: iter(nested.rows(name)) for name in self.widths}
                lookahead = dict.fromkeys(self.widths)
                previous = None
                first = {}
                last = {}
                totals = dict.fromkeys(self.widths, 0)
                for item in batches:
                    batch = self._read_batch(
                        item, previous, cursors, lookahead)
                    batch = _attach_sidecar(batch, sidecar)
                    _account_batch(batch, first, last, totals)
                    previous = item
                    yield batch
                self._finish(lookahead, totals, first, last)
            if sidecar is not None:
                sidecar.finish()
        finally:
            if sidecar is not None:
                sidecar.close()

    def _finish(self, lookahead, totals, first, last):
        if any(value is not None for value in lookahead.values()):
            raise ValueError("artifact contains unclaimed numeric rows")
        if totals != self.manifest["row_counts"]:
            raise ValueError("artifact row counts disagree")
        _endpoints(self.manifest, first, last)

    def _read_batch(self, item, previous, cursors, lookahead):
        self._validate_order(item, previous)
        rows = {name: self._take(name, item, cursors[name], lookahead)
                for name in self.widths}
        _row_counts(item, rows)
        if self.schema_version == 4:
            item["member_motion"] = _legacy_motion(
                item.get("member_motion"))
            item["schema_version"] = 4
        batch = batch_from_dict({**item, "numeric_rows": rows})
        self._validate_batch(batch, item)
        return batch

    @staticmethod
    def _take(name, item, cursor, lookahead):
        rows = []
        row = lookahead[name]
        if row is None:
            row = next(cursor, None)
        while row is not None and int(row[0]) == item["sample_index"]:
            _validate_row(name, item, row)
            rows.append(tuple(float(value) for value in row))
            row = next(cursor, None)
        lookahead[name] = row
        return rows

    @staticmethod
    def _validate_order(item, previous):
        if previous is not None and (
                item["sample_index"] <= previous["sample_index"]):
            raise ValueError("artifact samples are out of order")

    def _validate_batch(self, batch, item):
        from .automatic_contact_io_validation_evidence import batch_evidence

        capacity = (self.cfg.summary_capacity, self.cfg.impact_run_capacity)
        batch_evidence(batch, item, capacity)


def _row_counts(item, rows):
    expected = {
        "pair_summaries": item["pair_summary_count"],
        "pair_impact_runs": item["pair_impact_run_count"],
    }
    for name, count in expected.items():
        if len(rows[name]) != count:
            raise ValueError("artifact contains unclaimed numeric rows")


def _validate_row(name, item, row):
    if name in ARRAY_KEYS["sequence"] and int(
            row[1]) != item["capture_sequence"]:
        raise ValueError("artifact row capture sequence disagrees")
    if not all(math.isfinite(value) for value in row):
        raise ValueError("artifact array must contain finite values")


def _schema_value(manifest, name, expected, label):
    if manifest.get(name) != expected:
        raise ValueError(f"unsupported automatic-contact {label}")


def _sidecar_cursor(path):
    if path is None:
        return None
    from .automatic_contact_substep_replay import SubstepReplayCursor

    return SubstepReplayCursor(path)


def _attach_sidecar(batch, sidecar):
    if sidecar is None:
        return batch
    return replace(batch, substep_forces=sidecar.take(batch))


def _legacy_motion(value):
    if value is None:
        return None
    value["source"] = "pose_fd"
    for member in value["members"]:
        member["source"] = "pose_fd"
    return value


def _account_batch(batch, first, last, totals):
    fields = {"contact_poses": "contact_body_poses",
              "event_poses": "event_body_poses"}
    for name in totals:
        totals[name] += len(getattr(batch, fields.get(name, name)))
    for name in ("sample_index", "capture_sequence"):
        value = getattr(batch, name)
        first.setdefault(name, value)
        last[name] = value


def _endpoints(manifest, first, last):
    for name in first:
        expected = (first[name], last[name])
        actual = (manifest[f"first_{name}"], manifest[f"last_{name}"])
        if actual != expected:
            raise ValueError("artifact endpoint metadata disagrees")
