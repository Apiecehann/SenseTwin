"""Adapt pair summaries to the legacy control-step evidence contract."""
from types import SimpleNamespace

from .automatic_contact_geometry import scale


def summary_evidence_batch(batch):
    """Expose measured summaries as evidence without raw manifold rows."""
    rows = getattr(batch, "pair_summaries", ())
    if not rows:
        return batch
    values = dict(vars(batch))
    values["contacts"] = tuple(_summary_sample(row, batch) for row in rows)
    return SimpleNamespace(**values)


def _summary_sample(summary, batch):
    mean = summary.normal_impulse_ns / batch.duration_s
    normal = summary.first_normal_a_to_b
    substep_dt = batch.duration_s / summary.substep_count
    return SimpleNamespace(
        world=summary.world, shape0=summary.shape0, shape1=summary.shape1,
        body0=_summary_body(batch, summary.shape0),
        body1=_summary_body(batch, summary.shape1),
        midpoint_world_m=summary.first_midpoint_world_m,
        normal_a_to_b=normal,
        force_on_body0_world_n=scale(normal, -mean),
        torque_on_body0_contact_nm=(0.0, 0.0, 0.0),
        pair_summary=True, nearest_port=True,
        normal_impulse_ns=summary.normal_impulse_ns,
        absence_s=summary.longest_absent_substeps * substep_dt,
        source="newton_pair_summary")


def _summary_body(batch, shape):
    if shape == -1:
        return -1
    values = batch.shape_body
    return values.get(shape, -1) if hasattr(values, "get") else values[shape]
