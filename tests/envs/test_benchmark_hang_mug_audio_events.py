"""Hang-mug contact phases stay silent while handle calibration remains."""
from __future__ import annotations

from types import SimpleNamespace

from sensetwin.content import daily_product_assets
from sensetwin.envs.sim2real_bench.tasks_3d import task_3d_02_hang_mug


def _hang_mug_controller(monkeypatch):
    monkeypatch.setattr(
        daily_product_assets,
        "build_product",
        lambda *_args: "unused.usda",
    )
    monkeypatch.setattr(
        daily_product_assets,
        "mug_geometry",
        lambda _variant: {"aperture": (0.049, 0.0, 0.014)},
    )
    task = task_3d_02_hang_mug()
    return task.controller_factory(SimpleNamespace(device="cpu"))


def test_hang_mug_contact_phases_do_not_emit_custom_events(monkeypatch):
    controller = _hang_mug_controller(monkeypatch)
    waypoints = {waypoint.name: waypoint for waypoint in controller.wps}
    ctx = SimpleNamespace(custom_events=[])

    def emit(_strength, event):
        ctx.custom_events.append(event)

    ctx.emit = emit
    for name in ("grasp_mug", "thread_peg_tip", "seat_on_peg"):
        waypoint = waypoints[name]
        assert waypoint.on_enter is None
        controller.entered = False
        controller._begin_phase(waypoint, ctx)

    assert ctx.custom_events == []
    calibration = waypoints["approach_peg_tip"].on_enter
    assert calibration is not None
    assert calibration.__name__ == "cal_mug_handle"
