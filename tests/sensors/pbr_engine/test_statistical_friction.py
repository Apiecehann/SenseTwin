"""Bounded statistical friction contracts and deterministic PCM evidence."""
from types import SimpleNamespace
import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    continuous_friction_sources, friction_row,
)
from sensetwin.sensors.audio.automatic_contact_friction_stream import (
    activity_metrics, iter_chunks,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_stream import (
    FrictionChunk, aggregate_pair,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject,
)
from sensetwin.sensors.audio.pbr_engine.render.statistical_friction import (
    StatisticalFrictionRenderer, StatisticalFrictionSink,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction_plans as plans,
)

PORT = PortSpec("p", "point", radius_m=0.01)
ELEMENT = ElementSpec("e", "solid", "wood", (0.03, 0.01, 0.01),
                      boundary="free", rigid_body=True, ports=(PORT,))
SPEC = AssemblySpec((ELEMENT,), ())
TABLE = ElementSpec("t", "plate", "wood", (0.6, 0.4, 0.02),
                    boundary="free", rigid_body=True,
                    thickness_m=0.02, ports=(PORT,))
OBJECTS = (GroupObject("specimen", SPEC, 0.3879504),
           GroupObject("table", AssemblySpec((TABLE,), ()), 34.56,
                       is_static=True))


def _row(start=0.0, end=0.5, power=1.e-4, load=1.0, speed=0.1,
         force=0.01, source="pair", segment="seg"):
    return SimpleNamespace(
        source_id=source, segment_id=segment, start_s=start, end_s=end,
        port_a="specimen.e.p", port_b="table.t.p",
        normal_world=(0., 0., 1.), normal_load_n=load,
        tangential_force_world_n=(force, 0., 0.),
        slip_speed_m_s=speed, power_w=power, position_world_m=(0., 0., 0.02),
        material_a="wood", material_b="wood",
        member_a_poses_xyzw=(0., 0., 0., 0., 0., 0., 1.),
        member_b_poses_xyzw=(0., 0., 0., 0., 0., 0., 1.))


def _chunk(rows, start=0, stop=24000, index=0):
    row = rows[0]
    return FrictionChunk(row.source_id, row.segment_id, index,
                         "specimen", "table", start, stop, tuple(rows))


def _window(start=0, stop=24000, index=0, pre=0, tail=None):
    return SimpleNamespace(start_sample=start, stop_sample=stop,
                           pre_roll_start_sample=pre,
                           tail_stop_sample=tail or stop, chunk_index=index,
                           batches=())


def test_interval_start_keeps_last_and_single_row_sampleable():
    raw = SimpleNamespace(
        source_id="s", world=0, shape_pairs=((0, 1),), port_a="A.e.p",
        port_b="B.e.p", occupied_duration_s=0.5, occupied=True,
        tangential_impulse_ns=(0.01, 0., 0.), normal_world=(0., 0., 1.),
        normal_impulse_ns=1., slip_distance_m=0.1, friction_work_j=1.e-4,
        position_world_m=(0., 0., 0.), material_a="wood",
        material_b="wood", member_a_poses_xyzw=(0., 0., 0., 0., 0., 0., 1.),
        member_b_poses_xyzw=(0., 0., 0., 0., 0., 0., 1.))
    last = friction_row(raw, 0.5, 1.0, True, 0)
    single = friction_row(raw, 1.0, 1.5, True, 0)
    source = continuous_friction_sources((last, single))[0]
    assert last.sample_time_s == 0.5
    out = resample_friction_source(source, 96000, 48000)
    np.testing.assert_array_equal(out.power_w[24000:48000],
                                  np.full(24000, 2.e-4))
    np.testing.assert_array_equal(out.power_w[48000:72000],
                                  np.full(24000, 2.e-4))
    one = continuous_friction_sources((single,))[0]
    sampled = resample_friction_source(one, 72000, 48000)
    np.testing.assert_array_equal(sampled.power_w[48000:72000],
                                  np.full(24000, 2.e-4))


def test_zero_power_zero_force_is_exact_silence():
    chunk = _chunk((_row(power=0., force=0.),))
    pcm = np.zeros((48000, 1))
    StatisticalFrictionRenderer(OBJECTS).render_chunk(chunk, pcm)
    np.testing.assert_array_equal(pcm, 0.)


def test_release_holds_audited_pressure_for_exactly_960_samples():
    rows = (_row(end=0.5), _row(start=0.5, end=0.52, power=0., force=0.))
    renderer = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((48000, 1))
    renderer.render_chunk(_chunk(rows, stop=48000), pcm)
    held = pcm[24000:24960, 0]
    assert np.all(held == pcm[23999, 0])
    assert np.max(np.abs(held)) > 0.0
    np.testing.assert_array_equal(pcm[24960:], 0.0)
    audit = renderer.meta["audits"][-1]
    assert audit["released_samples"] == 960
    assert audit["released_energy_j"] > 0.0


def test_pair_aggregation_and_stable_chunk_identity():
    rows = (_row(load=1., power=1.e-4), _row(load=3., power=2.e-4))
    chunk = _chunk(rows)
    evidence = aggregate_pair(chunk)
    assert evidence.normal_load_n == pytest.approx(4.)
    assert evidence.power_w == pytest.approx(3.e-4)
    assert evidence.slip_speed_m_s == 0.1
    window = _window()
    chunks = tuple(iter_chunks((window,), rows=lambda _: rows))
    assert chunks[0].identity == chunk.identity


def test_producer_reexports_the_shared_friction_contract():
    from sensetwin.sensors.audio import automatic_contact_friction_stream

    assert automatic_contact_friction_stream.FrictionChunk is FrictionChunk
    assert automatic_contact_friction_stream.aggregate_pair is aggregate_pair


def test_window_keeps_lifecycle_segments_without_fabricating_ids():
    rows = (_row(end=0.25, segment="first"),
            _row(start=0.25, segment="second"))
    chunks = tuple(iter_chunks((_window(),), rows=lambda _: rows))
    assert {chunk.segment_id for chunk in chunks} == {"first", "second"}
    assert len({chunk.identity for chunk in chunks}) == 2


def test_thresholds_and_zero_power_forced_audit():
    renderer = StatisticalFrictionRenderer(OBJECTS)
    below = _chunk((_row(load=0.5e-6),))
    pcm = np.zeros((24000, 1))
    renderer.render_chunk(below, pcm)
    np.testing.assert_array_equal(pcm, 0.)
    forced_row = _row(start=0.5, end=1.0, power=0., force=0.01)
    forced = _chunk((forced_row,), start=24000, stop=48000)
    pcm = np.zeros((48000, 1))
    renderer.render_chunk(forced, pcm)
    audit = renderer.meta["audits"][-1]
    assert audit["P_eq_0_F_nonzero_samples"] == 24000


def test_window_consistency_seek_and_stop_restart():
    chunk = _chunk((_row(),))
    first = StatisticalFrictionRenderer(OBJECTS)
    pcm = np.zeros((24000, 1))
    first.render_window(_window(), (chunk,), pcm)
    second = StatisticalFrictionRenderer(OBJECTS)
    second.seek(24000)
    other = np.zeros((48000, 1))
    second.render_chunk(chunk, other)
    np.testing.assert_array_equal(other[:24000], pcm)
    second.stop()
    restarted = np.zeros((48000, 1))
    second.render_chunk(chunk, restarted)
    np.testing.assert_array_equal(restarted[:24000], pcm)


def test_multiple_microphones_have_distinct_deterministic_phase():
    listeners = tuple(SimpleNamespace(receiver_at=lambda t, x=x: x)
                      for x in ((1., 0., 0.), (2., 0., 0.)))
    chunk = _chunk((_row(),))
    renderer = StatisticalFrictionRenderer(OBJECTS, listeners=listeners)
    pcm = np.zeros((24000, 2))
    renderer.render_chunk(chunk, pcm)
    assert not np.array_equal(pcm[:, 0], pcm[:, 1])
    assert np.max(np.abs(pcm[:, 0])) > 0.


def test_energy_ledger_and_cache_upper_bounds():
    cache = plans.PairPlanCache(
        max_pairs=2, max_facets=3, max_bytes=2_000_000)
    renderer = StatisticalFrictionRenderer(OBJECTS, cache=cache)
    for index in range(4):
        row = _row(source=f"pair-{index}", segment="seg")
        pcm = np.zeros((24000, 1))
        renderer.render_chunk(_chunk((row,), index=index), pcm)
        assert cache.stats()["pair_plans"] <= 2
        assert cache.stats()["facet_plans"] <= 3
        assert cache.stats()["bytes_used"] <= cache.max_bytes
    for pair in renderer.energy.audit()["pair_energy"]:
        assert pair["R_tex"] <= pair["A_tex"]
        total = sum(pair[key] for key in (
            "R_tex", "R_mod", "L_mod", "V_mod", "W_unradiated"))
        assert total == pytest.approx(pair["W_allowance"])
        assert pair["I_mod"] == pair["V_mod"] + pair["R_mod"] + pair["L_mod"]


def test_pair_plan_compiles_once_across_load_and_mu_changes():
    cache = plans.PairPlanCache()
    renderer = StatisticalFrictionRenderer(OBJECTS, cache=cache)
    pcm = np.zeros((48000, 1))
    first = _chunk((_row(end=0.5, load=1.0, force=0.01),), stop=24000)
    second = _chunk((_row(start=0.5, end=1.0, load=8.0, force=1.6),),
                    start=24000, stop=48000, index=1)
    renderer.render_chunk(first, pcm)
    renderer.render_chunk(second, pcm)
    assert cache.stats()["compiles"] == 1
    row = renderer.meta["energy"]["pair_energy"][0]
    assert row["reference_load_n"] == pytest.approx(1.0)
    assert row["contact_mu"] == pytest.approx(0.01)


def test_allowance_is_48_sample_energy_not_48_times_power():
    low = StatisticalFrictionRenderer(OBJECTS, sample_rate=24000)
    high = StatisticalFrictionRenderer(OBJECTS, sample_rate=48000)
    low.render_chunk(_chunk((_row(),), stop=24000), np.zeros((24000, 1)))
    high.render_chunk(_chunk((_row(),), stop=24000), np.zeros((24000, 1)))
    low_row = low.meta["energy"]["pair_energy"][0]
    high_row = high.meta["energy"]["pair_energy"][0]
    expected = 1.e-4 * 0.5
    assert low_row["W_allowance"] == pytest.approx(expected)
    assert high_row["W_allowance"] == pytest.approx(expected)


def test_geometry_mass_boundary_and_density_provenance():
    from sensetwin.sensors.audio.pbr_engine.render import (
        statistical_friction_geometry as geometry,
    )
    geometry_audit = geometry.geometry_audit
    audit = geometry_audit(OBJECTS, "table", "table.t.p",
                           SimpleNamespace(mass_kg=1.0))
    assert audit["mass_kg"] == 34.56
    assert audit["observation_mass_used"] is False
    assert audit["boundary"] == "free"
    assert audit["is_static_meaning"] == "kinematic_ground_only"


def test_sink_writes_each_window_once():
    sink = StatisticalFrictionSink(StatisticalFrictionRenderer(OBJECTS),
                                   np.zeros((48000, 1)))
    chunk = _chunk((_row(),), stop=48000)
    sink.write_window(_window(stop=48000), (chunk,))
    assert sink.chunks_written == 0
    assert np.any(sink.pcm)


def test_activity_metrics_use_release_without_inflating_allowance():
    rows = (_row(end=0.5), _row(start=0.5, end=0.6, power=0.0, force=0.0))
    metrics = activity_metrics(rows)
    assert metrics["active_samples"] == pytest.approx(0.52 * 48000)
    assert metrics["captured_work_j"] == pytest.approx(1.e-4 * 0.5)
    assert metrics["allowance_work_j"] == pytest.approx(1.e-4 * 0.5)


def test_texture_has_no_legacy_2_93_hz_tile_modulation():
    from sensetwin.sensors.audio.pbr_engine.render import (
        statistical_friction_texture as texture_module,
    )
    STATION_COUNT = texture_module.STATION_COUNT
    count = 4 * STATION_COUNT
    texture = texture_module.texture_window(71, 0, count, 1200.0, 48000)
    grain = texture_module.grain_modulation(72, 0, count, 0.35, True)
    for values in (texture, grain):
        first = values[1024:STATION_COUNT]
        repeated = values[STATION_COUNT + 1024:2 * STATION_COUNT]
        assert abs(np.corrcoef(first, repeated)[0, 1]) < 0.1


def test_absolute_texture_and_grain_slices_are_window_independent():
    from sensetwin.sensors.audio.pbr_engine.render import (
        statistical_friction_texture as texture_module,
    )
    STATION_COUNT = texture_module.STATION_COUNT
    count = 4 * STATION_COUNT
    start = STATION_COUNT
    stop = 2 * STATION_COUNT
    texture = texture_module.texture_window(73, 0, count, 1200.0, 48000)
    grain = texture_module.grain_modulation(74, 0, count, 0.35, True)
    np.testing.assert_allclose(
        texture_module.texture_window(73, start, stop, 1200.0, 48000),
        texture[start:stop], rtol=0.0, atol=1.e-12)
    np.testing.assert_allclose(
        texture_module.grain_modulation(
            74, start, stop - start, 0.35, True),
        grain[start:stop], rtol=0.0, atol=1.e-12)
