"""Cross-window ownership, deterministic texture and PCM invariance."""
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_apply import (
    StreamingApplyTransformer,
)
from sensetwin.sensors.audio.automatic_contact_apply_stream import (
    _partition_record,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_stream import (
    FrictionChunk, row_from_contact,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_activity as activity,
)
from tests.sensors.pbr_engine.test_statistical_friction import (
    OBJECTS, _chunk, _row, _window,
)


def _batch(index):
    return SimpleNamespace(sample_index=index, time_s=index / 30.0,
                           duration_s=1.0 / 30.0)


def _transformer():
    transformer = StreamingApplyTransformer.__new__(StreamingApplyTransformer)
    transformer.first = True
    transformer._pending_records = []
    return transformer


def _core_chunks(core_s):
    transformer = _transformer()
    step = round(core_s * 30)
    chunks = []
    for start in range(0, 30, step):
        stop = start + step
        batches = tuple(_batch(index) for index in range(start, stop + 1))
        window = SimpleNamespace(start_sample=start, stop_sample=stop,
                                 pre_roll_start_sample=0, chunk_index=start,
                                 batches=batches)
        selected = transformer._core_batches(window)
        rows = tuple(_row(start=max(0.0, batch.time_s - batch.duration_s),
                          end=batch.time_s) for batch in selected
                     if batch.time_s > 0.0)
        acoustics = SimpleNamespace(friction_sources=rows)
        audible = _window(start * 1600, stop * 1600, index=start)
        transformer._stop_s = stop / 30.0
        chunks.extend(transformer._chunks(audible, selected, acoustics))
    return chunks


def test_batch_interval_ownership_has_no_gap_or_overlap():
    transformer = _transformer()
    first = transformer._core_batches(SimpleNamespace(
        start_sample=0, stop_sample=2, pre_roll_start_sample=0,
        batches=tuple(_batch(index) for index in range(3))))
    second = transformer._core_batches(SimpleNamespace(
        start_sample=2, stop_sample=4, pre_roll_start_sample=1,
        batches=tuple(_batch(index) for index in range(1, 5))))
    assert [batch.sample_index for batch in first] == [0, 1, 2]
    assert [batch.sample_index for batch in second] == [3, 4]


def test_powered_samples_are_covered_once_for_both_core_sizes():
    for core_s in (0.5, 1.0):
        chunks = _core_chunks(core_s)
        powered = np.zeros(48000, dtype=int)
        for chunk in chunks:
            tracks = activity.row_tracks(
                chunk, chunk.start_sample, chunk.stop_sample, 48000)
            powered[chunk.start_sample:chunk.stop_sample] += tracks["P"] > 0.0
        np.testing.assert_array_equal(powered, 1)


def test_boundary_impact_is_deferred_once_to_the_next_window():
    current, pending = [], []
    records = [SimpleNamespace(time_s=value) for value in (0.25, 0.5, 0.75)]
    for record in records:
        _partition_record(record, 0.0, 0.5, current, pending)
    assert current == records[:1]
    assert pending == records[1:]


def test_constant_pcm_and_energy_do_not_depend_on_core_size():
    outputs = []
    for core_s in (0.5, 1.0):
        renderer = StatisticalFrictionRenderer(OBJECTS)
        pcm = np.zeros((48000, 1))
        for chunk in _core_chunks(core_s):
            renderer.render_chunk(chunk, pcm)
        outputs.append(pcm)
        energy = renderer.meta["energy"]["pair_energy"][0]
        assert energy["W_captured"] == pytest.approx(0.001)
        assert energy["W_allowance"] == pytest.approx(0.001)
        assert energy["active_runs"] == 1
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=0.0, atol=1.e-12)


def test_row_metrics_have_no_release_across_core_boundaries():
    rows = (_row(end=0.5), _row(start=0.5, end=0.6, power=0., force=0.))
    whole = activity.row_activity_metrics(rows)
    split = activity.row_activity_metrics(rows[:1])
    tail = activity.row_activity_metrics(rows[1:])
    assert split["captured_work_j"] + tail["captured_work_j"] == (
        pytest.approx(whole["captured_work_j"]))
    assert split["active_samples"] + tail["active_samples"] == 24000


def test_render_window_uses_absolute_texture_stations():
    absolute = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((48000, 1))
    absolute.render_chunk(_chunk((_row(start=0.5, end=1.0),),
                                start=24000, stop=48000), pcm)
    local = StatisticalFrictionRenderer(OBJECTS)
    window = SimpleNamespace(start_sample=0, stop_sample=24000,
                             absolute_start_sample=24000, chunk_index=1)
    chunk = _chunk((_row(end=0.5),), stop=24000, index=1)
    other = np.zeros((24000, 1))
    local.render_window(window, (chunk,), other)
    np.testing.assert_allclose(other, pcm[24000:], rtol=0.0, atol=1.e-12)


def test_local_render_windows_keep_one_absolute_active_run():
    renderer = StatisticalFrictionRenderer(OBJECTS)
    for index, start in enumerate((0, 24000)):
        window = SimpleNamespace(start_sample=0, stop_sample=24000,
                                 absolute_start_sample=start,
                                 chunk_index=index)
        chunk = _chunk((_row(end=0.5),), stop=24000, index=index)
        renderer.render_window(window, (chunk,), np.zeros((24000, 1)))
    energy = renderer.meta["energy"]["pair_energy"][0]
    assert energy["active_runs"] == 1


def test_microphone_history_removes_cross_window_propagation_gap():
    listener = SimpleNamespace(receiver_at=lambda t: (0.0, 0.0, 1.02))
    whole = StatisticalFrictionRenderer(OBJECTS, listeners=(listener,))
    pcm = np.zeros((48000, 1))
    moved = SimpleNamespace(**(vars(_row(start=0.5, end=1.0)) | {
        "position_world_m": (0.01, 0.0, 0.02)}))
    whole.render_chunk(_chunk((_row(end=0.5), moved), stop=48000), pcm)
    split = StatisticalFrictionRenderer(OBJECTS, listeners=(listener,))
    other = np.zeros((48000, 1))
    for index, start in enumerate((0, 24000)):
        window = SimpleNamespace(start_sample=0, stop_sample=24000,
                                 absolute_start_sample=start,
                                 chunk_index=index)
        row = _row(end=0.5) if index == 0 else SimpleNamespace(
            **(vars(moved) | {"start_s": 0.0}))
        chunk = _chunk((row,), stop=24000, index=index)
        sink = np.zeros((24000, 1))
        split.render_window(window, (chunk,), sink)
        other[start:start + 24000] = sink
    np.testing.assert_allclose(other, pcm, rtol=0.0, atol=1.e-12)


def test_seed_changes_with_segment_pair_and_contact_ports():
    first = StatisticalFrictionRenderer(OBJECTS)
    second = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    other = np.zeros((24000, 1))
    first.render_chunk(_chunk((_row(segment="a"),), stop=24000), pcm)
    second.render_chunk(_chunk((_row(segment="b"),), stop=24000), other)
    assert not np.array_equal(pcm, other)


@pytest.mark.parametrize("field,value", [
    ("start_s", float("nan")), ("end_s", 0.0), ("power_w", -1.0),
    ("normal_load_n", float("inf")), ("power_w", 1.0),
    ("member_a_poses_xyzw", (0.0, 0.0, float("nan"), 1.0)),
])
def test_invalid_friction_evidence_is_rejected(field, value):
    row = SimpleNamespace(**(vars(_row()) | {field: value}))
    with pytest.raises(ValueError):
        FrictionChunk(row.source_id, row.segment_id, 0, "specimen", "table",
                      0, 24000, (row,))


def test_duplicate_contact_interval_is_rejected():
    row = _row()
    with pytest.raises(ValueError, match="Duplicate"):
        FrictionChunk(row.source_id, row.segment_id, 0, "specimen", "table",
                      0, 24000, (row, row))


def test_roundoff_adjacency_is_preserved_without_merging():
    boundary = 1.0 / 30.0
    rows = (_row(end=boundary),
            _row(start=boundary - 2.e-16, end=2.0 * boundary))
    chunk = FrictionChunk(rows[0].source_id, rows[0].segment_id, 0,
                          "specimen", "table", 0, 24000, rows)
    assert len(chunk.rows) == 2
    assert chunk.rows[0].end_s == boundary
    assert chunk.rows[1].start_s == boundary - 2.e-16


def test_materially_overlapping_conflicting_evidence_is_rejected():
    rows = (_row(end=1.0 / 30.0),
            _row(start=1.0 / 30.0 - 1.e-6, end=2.0 / 30.0, load=2.0))
    with pytest.raises(ValueError, match="Duplicate"):
        FrictionChunk(rows[0].source_id, rows[0].segment_id, 0,
                      "specimen", "table", 0, 24000, rows)


def test_interval_integrated_power_ratio_need_not_equal_one():
    row = SimpleNamespace(**(vars(_row(power=4.e-3)) | {
        "power_evidence": "interval_integrated"}))
    chunk = FrictionChunk(row.source_id, row.segment_id, 0, "specimen",
                          "table", 0, 24000, (row,))
    normalized = row_from_contact(chunk.rows[0])
    assert normalized.power_w == 4.e-3
    assert normalized.power_evidence == "interval_integrated"


@pytest.mark.parametrize("changes", [
    {"tangential_force_world_n": (0.0, 0.0, 0.0)},
    {"slip_speed_m_s": 0.0},
])
def test_integrated_positive_power_requires_traction_and_slip(changes):
    row = SimpleNamespace(**(vars(_row(power=4.e-3)) | changes | {
        "power_evidence": "interval_integrated"}))
    with pytest.raises(ValueError, match="requires traction and slip"):
        FrictionChunk(row.source_id, row.segment_id, 0, "specimen",
                      "table", 0, 24000, (row,))


def test_unknown_power_evidence_marker_is_rejected():
    row = SimpleNamespace(**(vars(_row()) | {
        "power_evidence": "unknown"}))
    with pytest.raises(ValueError, match="Unknown friction power"):
        FrictionChunk(row.source_id, row.segment_id, 0, "specimen",
                      "table", 0, 24000, (row,))


def test_window_rejects_chunk_outside_owned_core():
    renderer = StatisticalFrictionRenderer(OBJECTS)
    with pytest.raises(ValueError, match="owned window"):
        renderer.render_window(_window(stop=12000),
                               (_chunk((_row(),), stop=24000),),
                               np.zeros((24000, 1)))
