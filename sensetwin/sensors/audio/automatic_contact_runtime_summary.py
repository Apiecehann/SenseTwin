"""Validation and conversion of acoustic pair drains into capture batches."""
from __future__ import annotations

from dataclasses import is_dataclass, replace


def summary_batch(batch, summary, cfg):
    _reject_incomplete(summary)
    _check_capacities(summary, cfg)
    if not is_dataclass(batch):
        raise TypeError("automatic capture needs a dataclass batch")
    return replace(
        batch, pair_summaries=_audio_summaries(summary.summaries),
        pair_impact_runs=_audio_impacts(
            summary.impact_runs, batch.sample_index))


def _reject_incomplete(summary):
    _check_substeps(summary)
    count = getattr(summary, "invalid_contact_normals", 0)
    if count and not _partitioned(summary):
        _reject_invalid_normals(summary, count)
    if _overflow(summary):
        raise RuntimeError("acoustic pair acquisition capacity exceeded")


def _overflow(summary):
    return (summary.overflowed or summary.dropped_impact_runs
            or summary.dropped_contact_rows)


def _partitioned(summary):
    rows = getattr(summary, "substep_forces", None)
    points = getattr(rows, "contact_points", None)
    return points is not None and "fault_count" in points


def _check_substeps(summary):
    forces = getattr(summary, "substep_forces", None)
    if forces is not None and forces.overflowed:
        raise RuntimeError("substep force acquisition capacity exceeded")


def _reject_invalid_normals(summary, count):
    row = summary.first_invalid_contact_row
    world = summary.first_invalid_contact_world
    shapes = (summary.first_invalid_contact_shape0,
              summary.first_invalid_contact_shape1)
    normal = summary.first_invalid_contact_normal
    raise RuntimeError(
        f"acoustic pair capture rejected {count} invalid contact normal(s); "
        f"first row={row}, world={world}, shapes={shapes}, normal={normal}; "
        "solver normals must be finite and nonzero")


def _check_capacities(summary, cfg):
    if len(summary.summaries) > cfg.summary_capacity:
        raise RuntimeError("acoustic pair summary capacity exceeded")
    if len(summary.impact_runs) > cfg.impact_run_capacity:
        raise RuntimeError("acoustic impact run capacity exceeded")


def _audio_summaries(rows):
    from .automatic_contact_model import PairAcousticSummary
    names = PairAcousticSummary.__dataclass_fields__
    return tuple(PairAcousticSummary(**{
        name: getattr(row, name) for name in names})
        for row in rows)


def _audio_impacts(rows, sample_index):
    from .automatic_contact_model import PairImpactRun

    return tuple(PairImpactRun(**{
        name: sample_index if name == "sample_index" else getattr(row, name)
        for name in PairImpactRun.__dataclass_fields__}) for row in rows)
