"""Bounded streaming apply coordination and scalar window metrics."""
from types import SimpleNamespace

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.automatic_contact_apply import (
    StreamingApplyTransformer,
)
from sensetwin.sensors.audio.automatic_contact_stream import ContactWindow
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from tests.sensors.audio.automatic_contact_fixtures import DT
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    Sink, capture, impact_events, motion_record, moving,
)
from tests.sensors.audio.automatic_contact_v4_fixtures import member


class ContactReader:
    def __init__(self, windows):
        self.windows = windows
        self.cfg = AutomaticContactCfg(
            shape_members={"A.shape": "A", "B.shape": "B"},
            body_members={"A": "A", "B": "B"},
            body_to_member={name: {
                "position_m": [0.0, 0.0, 0.0],
                "quaternion_world_xyzw": [0.0, 0.0, 0.0, 1.0],
            } for name in ("A", "B")})
        self.manifest = {"policy": __import__(
            "tests.sensors.audio.automatic_contact_fixtures",
            fromlist=["policy"]).policy()}
        self.core_s = 2 * DT
        self.pre_roll_s = 0.0
        self.tail_s = 0.0

    def iter_windows(self):
        return iter(self.windows)


class ObservationReader:
    path = "observation"
    n_samples = 4800
    sample_rate = 100
    channel_count = 1

    def __init__(self):
        self.scene = (member("A"), member("B"))

    def iter_windows(self):
        observation = CausalSceneObservation(
            "group_impact", 4 * DT, 4800, 0,
            contact_mu=0.35, group_objects=self.scene)
        yield SimpleNamespace(
            observation=observation, start_sample=0, stop_sample=4,
            pre_roll_start_sample=0, tail_stop_sample=4,
            sample_rate=self.sample_rate)


def test_streaming_apply_emits_once_and_returns_bounded_metrics():
    first = capture(0, member_motion=motion_record(0.0))
    impact = moving(1)
    later = capture(2, member_motion=motion_record(0.0))
    last = capture(3, member_motion=motion_record(0.0))
    boundary = capture(4, member_motion=motion_record(0.0))
    for item in (first, impact, later, last, boundary):
        item.shape_labels = dict(enumerate(item.shape_labels))
    windows = (
        ContactWindow(0, 2, 0, 2, (first, impact, later), 0),
        ContactWindow(2, 4, 0, 4, (later, last, boundary), 1),
    )
    events, friction = Sink(), Sink()
    transformer = StreamingApplyTransformer(
        ObservationReader(), ContactReader(windows), events, friction)
    applied = tuple(transformer.iter_windows())
    assert len(applied) == 2
    assert len(events.events) == 1
    assert events.events[0].payload["kind"] == "impact"
    assert all(item.window.batches for item in applied)
    assert all(item.observation.group_auto_measured for item in applied)
    assert set(applied[0].metrics) == {
        "captured_work_j", "allowance_work_j", "active_friction_samples",
        "push_onset_count", "motion_unknown_count"}
    assert applied[0].metrics["motion_unknown_count"] == 2
    assert applied[1].metrics["motion_unknown_count"] == 0
    assert transformer.metrics["push_onset_count"] == 0


def test_streaming_apply_does_not_reprocess_pre_roll():
    first = capture(0, member_motion=motion_record(0.0))
    impact = moving(1)
    later = capture(2, member_motion=motion_record(0.0))
    boundary = capture(3, member_motion=motion_record(0.0))
    for item in (first, impact, later, boundary):
        item.shape_labels = dict(enumerate(item.shape_labels))
    windows = (
        ContactWindow(0, 2, 0, 2, (first, impact), 0),
        ContactWindow(2, 3, 0, 3, (first, impact, later, boundary), 1),
    )
    events, friction = Sink(), Sink()
    transformer = StreamingApplyTransformer(
        ObservationReader(), ContactReader(windows), events, friction)
    tuple(transformer.iter_windows())
    assert len(events.events) == 1


def test_stop_batch_impact_is_emitted_once_across_windows():
    items = [capture(0, member_motion=motion_record(0.0)), moving(1),
             capture(2, member_motion=motion_record(0.0))]
    for item in items:
        item.shape_labels = dict(enumerate(item.shape_labels))
        item.time_s = item.sample_index * DT
    windows = (ContactWindow(0, 1, 0, 1, tuple(items[:2]), 0),
               ContactWindow(1, 2, 0, 2, tuple(items[1:]), 1))
    events = Sink()
    transformer = StreamingApplyTransformer(
        ObservationReader(), ContactReader(windows), events, Sink())
    applied = tuple(transformer.iter_windows())
    assert len(events.events) == 1
    impact = events.events[0].payload["event"]
    assert impact in applied[0].events + applied[1].events


def test_streaming_apply_accumulates_bounded_impact_and_push_onset(
        monkeypatch):
    from sensetwin.sensors.audio import automatic_contact_apply_stream

    class ExtendedObservationReader(ObservationReader):
        def iter_windows(self):
            for item in super().iter_windows():
                yield SimpleNamespace(
                    **(vars(item) | {"stop_sample": 8,
                                     "tail_stop_sample": 8}))

    items = [capture(0, member_motion=motion_record(0.0)), moving(1)]
    items.extend(capture(index, member_motion=motion_record(0.0))
                 for index in (2, 3, 4, 5))
    items.extend((moving(6, delta=0.0), capture(7)))
    items.append(capture(8))
    for item in items:
        item.shape_labels = dict(enumerate(item.shape_labels))
    windows = (
        ContactWindow(0, 2, 0, 2, tuple(items[:3]), 0),
        ContactWindow(2, 7, 0, 7, tuple(items[2:7]), 1),
        ContactWindow(7, 8, 0, 8, tuple(items[7:9]), 2),
    )
    records = []

    class ObservedEvents(automatic_contact_apply_stream._WindowEvents):
        def __init__(self):
            super().__init__()
            records.append(self)

    monkeypatch.setattr(
        automatic_contact_apply_stream, "_WindowEvents", ObservedEvents)
    events = Sink()
    transformer = StreamingApplyTransformer(
        ExtendedObservationReader(), ContactReader(windows), events, Sink())
    applied = tuple(transformer.iter_windows())
    assert [event.payload["kind"] for event in events.events] == [
        "impact", "push_onset"]
    assert [item.metrics["push_onset_count"] for item in applied] == [0, 1, 1]
    assert transformer.metrics["push_onset_count"] == 1
    assert [len(item.events) for item in applied] == [1, 0, 0]
    assert [len(item.records) for item in records] == [1, 1, 0]
    assert len({id(item) for item in records}) == len(windows)


def test_window_event_merge_replaces_duplicate_and_keeps_unrelated():
    from sensetwin.sensors.audio.automatic_contact_apply_stream import (
        _merge_events,
    )
    from tests.sensors.audio.test_automatic_contact_apply import event
    generated, _ = impact_events(moving(1))
    generated = generated[0].payload["event"]
    unrelated = event(3 * DT)
    merged = _merge_events((event(DT), unrelated), (generated,))
    assert merged == (generated, unrelated)


def test_run_streaming_apply_accepts_real_lazy_contact_reader(tmp_path):
    from sensetwin.runtime.telemetry import ChunkSpool, Record
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts, save_automatic_contacts,
    )
    from sensetwin.sensors.audio.automatic_contact_stream import (
        run_streaming_apply,
    )
    from tests.sensors.audio.test_automatic_contact_apply import cfg

    captures = tuple(capture(index, duration=1 / 30,
                             member_motion=motion_record(0.0))
                     for index in range(600))
    for item in captures:
        item.shape_labels = dict(enumerate(item.shape_labels))
    path = tmp_path / "contacts.npz"
    save_automatic_contacts(cfg(), captures, path)
    contacts = open_automatic_contacts(path)
    assert not hasattr(contacts, "iter_windows")

    observation = CausalSceneObservation(
        "group_impact", 1.0, 48000, 0,
        contact_mu=0.35, group_objects=(member("A"), member("B")))
    observed = SimpleNamespace(
        path="observation", n_samples=4800, sample_rate=48000,
        channel_count=1, scene=observation.group_objects)

    def windows():
        for index in range(20):
            start = index * 48000
            yield SimpleNamespace(
                observation=observation, start_sample=start,
                stop_sample=start + 48000, pre_roll_start_sample=start,
                tail_stop_sample=start + 48000, sample_rate=48000)

    observed.iter_windows = windows
    manifest = run_streaming_apply(
        contacts, tmp_path / "telemetry", observation_reader=observed,
        spool_factory=ChunkSpool, record_factory=Record)
    assert manifest.window == {
        "core_s": 1.0, "pre_roll_s": 2.0, "tail_s": 4.0}
    assert manifest.metrics["window_count"] >= 1
    assert manifest.metrics["batch_count"] >= 600


def test_render_driver_adapts_real_lazy_contact_reader(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from sensetwin.learning.visualization import observation_reader, render_driver
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts, save_automatic_contacts,
    )
    from tests.sensors.audio.test_automatic_contact_apply import cfg

    captures = tuple(capture(index, duration=1 / 30,
                             member_motion=motion_record(0.0))
                     for index in range(600))
    for item in captures:
        item.shape_labels = dict(enumerate(item.shape_labels))
    path = tmp_path / "render-contacts.npz"
    save_automatic_contacts(cfg(), captures, path)
    observation = CausalSceneObservation(
        "group_impact", 1.0, 48000, 0,
        contact_mu=0.35, group_objects=(member("A"), member("B")))
    def windows():
        for index in range(20):
            start = index * 48000
            yield SimpleNamespace(
                observation=observation, start_sample=start,
                stop_sample=start + 48000, pre_roll_start_sample=start,
                tail_stop_sample=start + 48000, sample_rate=48000)

    opened = SimpleNamespace(iter_windows=lambda: iter(windows()))
    monkeypatch.setattr(observation_reader, "open_observation_artifact",
                        lambda *_args, **_kwargs: nullcontext(opened))
    manifest = {
        "path": "apply", "contacts_path": str(path),
        "observation_path": "observation",
        "window": {"core_s": 1.0, "pre_roll_s": 2.0, "tail_s": 4.0},
    }
    contacts = open_automatic_contacts(path)
    applied = tuple(render_driver._iter_applied(
        contacts, manifest, (Sink(), Sink())))
    assert applied
    assert applied[0].start_sample == 0
    assert applied[1].start_sample == 48000
    assert all(item.window.batches for item in applied)
