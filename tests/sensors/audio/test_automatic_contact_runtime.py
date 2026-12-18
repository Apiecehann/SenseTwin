"""CPU-only automatic-contact capture, rebinding and save contracts."""
from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.envs.cfg_sensors import SensorsCfg
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)


class FakeRecorder:
    def __init__(self, batches=()):
        self.batches = list(batches)
        self.reads = []
        self.resets = 0
        self.closed = False

    def read(self, manager, time_s, duration_s):
        self.reads.append((manager, time_s, duration_s))
        return self.batches.pop(0)

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


def _cfg(**changes):
    values = dict(
        shape_members={"a": "A", "b": "B"},
        body_members={"body_a": "A", "body_b": "B"},
        external_shapes=("ground",), ignored_shapes=(),
        external_radii_m={"ground": 0.5},
        body_to_member={
            "A": {"position_m": (1, 0, 0)},
            "B": {"quaternion_world_xyzw": (0, 0, 0, 1)},
        },
        summary_capacity=4096, impact_run_capacity=4096,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def _batch(shape_labels=("a", "b", "ground"),
           body_labels=("body_a", "body_b"), time_s=0.0):
    return SimpleNamespace(
        shape_labels=shape_labels, body_labels=body_labels, time_s=time_s)


def test_runtime_starts_empty_and_retains_only_latest_cpu_batch():
    recorder = FakeRecorder([_batch(), _batch()])
    runtime = AutomaticContactRuntime(_cfg(), recorder)
    assert runtime.batches == ()
    assert runtime.resolved_registry is None
    manager = object()
    first = runtime.capture(manager, 0.02, 0.02)
    second = runtime.capture(manager, 0.04, 0.02)
    assert runtime.batches == (second,)
    assert recorder.reads == [(manager, 0.02, 0.02),
                              (manager, 0.04, 0.02)]
    registry = runtime.resolved_registry
    assert registry.shape_members == {0: "A", 1: "B"}
    assert registry.body_members == {0: "A", 1: "B"}
    assert registry.external_shapes == frozenset({2})
    assert registry.external_radii_m == {2: 0.5}
    assert registry.body_to_member["A"].position_m == (1.0, 0.0, 0.0)


def test_repeated_control_time_returns_last_batch_without_reading():
    recorder = FakeRecorder([_batch(time_s=0.02)])
    runtime = AutomaticContactRuntime(_cfg(), recorder)
    first = runtime.capture(object(), 0.02, 0.02)
    second = runtime.capture(object(), 0.02, 0.02)
    assert second is first
    assert runtime.batches == (first,)
    assert len(recorder.reads) == 1


def test_registry_rebinds_when_model_labels_reorder():
    recorder = FakeRecorder([
        _batch(), _batch(("b", "a", "ground"), ("body_b", "body_a")),
    ])
    runtime = AutomaticContactRuntime(_cfg(), recorder)
    runtime.capture(None, 0.02, 0.02)
    previous = runtime.resolved_registry
    runtime.capture(None, 0.04, 0.02)
    assert runtime.resolved_registry is not previous
    assert runtime.resolved_registry.shape_members == {0: "B", 1: "A"}
    assert runtime.resolved_registry.body_members == {0: "B", 1: "A"}


def test_same_labels_reuse_registry_and_reset_clears_everything():
    recorder = FakeRecorder([_batch(), _batch()])
    runtime = AutomaticContactRuntime(_cfg(), recorder)
    runtime.capture(None, 0.02, 0.02)
    registry = runtime.resolved_registry
    runtime.capture(None, 0.04, 0.02)
    assert runtime.resolved_registry is registry
    runtime.reset()
    assert runtime.batches == ()
    assert runtime.resolved_registry is None
    assert recorder.resets == 1


def test_missing_and_duplicate_labels_are_refused():
    runtime = AutomaticContactRuntime(
        _cfg(), FakeRecorder([_batch(("b", "ground"))]))
    with pytest.raises(ValueError, match="absent from model"):
        runtime.capture(None, 0.02, 0.02)
    duplicate = _cfg(shape_members={"a": "A"})
    runtime = AutomaticContactRuntime(duplicate, FakeRecorder([
        _batch(("a", "a")),
    ]))
    with pytest.raises(ValueError, match="duplicate shape label"):
        runtime.capture(None, 0.02, 0.02)


def test_save_delegates_to_lazy_automatic_contact_io(monkeypatch):
    module = ModuleType("sensetwin.sensors.audio.automatic_contact_io")
    calls = []
    module.save_automatic_contacts = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    recorder = FakeRecorder([_batch()])
    cfg = _cfg()
    runtime = AutomaticContactRuntime(cfg, recorder)
    batch = runtime.capture(None, 0.02, 0.02)
    runtime.save("result.npz")
    assert calls == [(cfg, (batch,), "result.npz")]
    runtime.close()
    assert recorder.closed


def test_runtime_drains_pair_summaries_once_per_control_time():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Batch:
        sample_index: int = 0
        shape_labels: tuple = ("a", "b", "ground")
        body_labels: tuple = ("body_a", "body_b")
        time_s: float = 0.02
        pair_summaries: tuple = ()
        pair_impact_runs: tuple = ()

    row = SimpleNamespace(
        world=0, shape0=0, shape1=1, substep_count=2,
        occupied_substeps=1, first_occupied_substep=1,
        last_occupied_substep=1, longest_absent_substeps=1,
        normal_impulse_ns=0.2, tangential_impulse_ns=(0.1, 0.0, 0.0),
        friction_work_j=0.01, slip_distance_m=0.02,
        first_closing_speed_m_s=0.1, first_midpoint_world_m=(0, 0, 0),
        first_normal_a_to_b=(0, 0, -1),
        occupancy_packed_bits=0b10,
        rolling_work_j=0.0, spin_work_j=0.0, slip_speed_m_s=0.0,
        rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0,
    )

    class SummaryRecorder(FakeRecorder):
        def __init__(self):
            super().__init__([Batch()])
            self.summary_reads = []

        def read_acoustic_summary(self, time_s):
            self.summary_reads.append(time_s)
            return SimpleNamespace(
                summaries=(row,), impact_runs=(), overflowed=False,
                dropped_impact_runs=0, dropped_contact_rows=0)

    recorder = SummaryRecorder()
    runtime = AutomaticContactRuntime(_cfg(), recorder)
    first = runtime.capture(object(), 0.02, 0.02)
    second = runtime.capture(object(), 0.02, 0.02)
    assert second is first
    assert recorder.summary_reads == [0.02]
    assert first.pair_summaries[0].friction_work_j == 0.01
    assert first.pair_summaries[0].occupancy_packed_bits == 0b10
    assert first.pair_impact_runs == ()


def test_runtime_refuses_overflowed_pair_summary():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Batch:
        shape_labels: tuple = ("a", "b", "ground")
        body_labels: tuple = ("body_a", "body_b")
        time_s: float = 0.02
        pair_summaries: tuple = ()
        pair_impact_runs: tuple = ()

    class OverflowRecorder(FakeRecorder):
        def read_acoustic_summary(self, time_s):
            return SimpleNamespace(
                summaries=(), impact_runs=(), overflowed=True,
                dropped_impact_runs=0, dropped_contact_rows=0)

    runtime = AutomaticContactRuntime(
        _cfg(), OverflowRecorder([Batch()]))
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        runtime.capture(object(), 0.02, 0.02)
    assert runtime.batches == ()


def test_runtime_rejects_invalid_contact_normals_with_context():
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        _reject_incomplete,
    )

    summary = SimpleNamespace(
        overflowed=False, dropped_impact_runs=0, dropped_contact_rows=0,
        invalid_contact_normals=2, first_invalid_contact_row=3,
        first_invalid_contact_world=7, first_invalid_contact_shape0=0,
        first_invalid_contact_shape1=1,
        first_invalid_contact_normal=(0.0, 0.0, 0.0))
    with pytest.raises(RuntimeError) as caught:
        _reject_incomplete(summary)
    message = str(caught.value)
    assert "invalid contact normal" in message
    assert "row=3, world=7, shapes=(0, 1)" in message
    assert "capacity exceeded" not in message


def test_sensors_default_disables_automatic_contacts():
    assert SensorsCfg().automatic_contacts is None


def test_config_is_flat_and_serializable():
    cfg = AutomaticContactCfg(**vars(_cfg()))
    assert SensorsCfg(automatic_contacts=cfg).automatic_contacts == cfg
    assert cfg.body_to_member["A"]["position_m"] == (1, 0, 0)
    assert cfg.establish_force_n == 1.0


@pytest.mark.parametrize("changes", [
    {"shape_members": {"": "A"}},
    {"shape_members": {"a": -1}},
    {"body_members": {"body": " "}},
    {"external_shapes": ("a",)},
    {"ignored_shapes": ("ground",), "external_shapes": ("ground",)},
    {"external_radii_m": {"ground": 0.0}},
    {"external_radii_m": {"ground": float("inf")}},
    {"external_shapes": ("ground", "ground")},
    {"external_radii_m": {}},
    {"body_to_member": {}},
])
def test_config_refuses_invalid_identity_declarations(changes):
    values = dict(
        shape_members={"a": "A"}, body_members={"body": "A"},
        external_shapes=("ground",), external_radii_m={"ground": 0.5},
        body_to_member={"A": {}},
    )
    values.update(changes)
    with pytest.raises(ValueError):
        AutomaticContactCfg(**values)


def test_runtime_policy_is_lazy_and_carries_thresholds_and_frame():
    cfg = AutomaticContactCfg(
        establish_force_n=2.0, preload_window_s=0.04,
        world_frame={"origin_world_m": (1, 0, 0)},
        body_to_member={"A": {}}, body_members={"body": "A"})
    policy = cfg.runtime_policy()
    assert policy.establish_force_n == 2.0
    assert policy.preload_window_s == 0.04
    assert policy.group_frame.origin_world_m == (1, 0, 0)
    with pytest.raises(ValueError, match="finite and positive"):
        AutomaticContactCfg(capture_radius_m=0).runtime_policy()


def test_config_import_does_not_import_heavy_contact_modules():
    code = (
        "import sys; import sensetwin.envs.automatic_contact_cfg; "
        "assert 'sensetwin.sensors.audio.automatic_contact_model' "
        "not in sys.modules; assert 'newton' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
