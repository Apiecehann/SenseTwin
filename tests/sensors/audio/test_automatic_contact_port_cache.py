"""Exact-pose caching regressions for automatic-contact port placement."""
from __future__ import annotations

from sensetwin.sensors.audio import automatic_contact_ports
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_mapping import placed_ports
from sensetwin.sensors.audio.automatic_contact_ports import (
    AutomaticContactPortContext,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, objects, policy, registry,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    artifact, member, observation, static_captures,
)


def test_placed_port_cache_is_exact_pose_and_member_scoped():
    scene, settings = objects(), policy()
    context = AutomaticContactPortContext(scene, settings)
    assert context.byte_stats["bytes"] <= context.byte_stats["byte_limit"]
    reg, frame = registry(), settings.group_frame or GroupFrame()
    capture = batch(0)
    first = context.placed(capture, reg, frame)
    assert context.placed(capture, reg, frame) is first
    moved = context.placed(batch(0, a=(1.0, 0.0, 0.0)), reg, frame)
    assert moved != first
    assert moved == placed_ports(context.authored, batch(
        0, a=(1.0, 0.0, 0.0)), reg, frame)
    subset = context.placed(capture, reg, frame, members={"A"})
    assert tuple(port.member_id for port in subset) == ("A",)


def test_apply_builds_authored_ports_once(tmp_path, monkeypatch):
    calls = []
    original = automatic_contact_ports.authored_ports

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(automatic_contact_ports, "authored_ports", counted)
    apply_automatic_contact_window(
        observation((member("A"), member("B"))),
        artifact(tmp_path, static_captures()))
    assert len(calls) == 1
