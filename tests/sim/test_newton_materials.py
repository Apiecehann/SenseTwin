"""Check per-shape overrides before Newton finalizes the model."""

from types import SimpleNamespace

import pytest

from sensetwin.sim.backends import newton_materials as materials


def test_slope_patterns_preserve_unrelated_materials():
    builder = SimpleNamespace(
        shape_label=["tool/end", "tool/base", "table"],
        shape_material_kf=[10., 20., 30.],
        shape_material_mu=[0.2, 0.3, 0.4],
    )
    materials.apply_materials(builder, {
        "tool/*": {"kf": 409.37723},
        "tool/base": {"kf": 0},
    })
    assert builder.shape_material_kf == [409.37723, 0., 30.]
    assert builder.shape_material_mu == [0.2, 0.3, 0.4]


def test_omitted_slope_needs_no_buffer():
    builder = SimpleNamespace(shape_label=["tool"], shape_material_mu=[1.])
    materials.apply_materials(builder, {"tool": {"mu": 0.5}})
    assert builder.shape_material_mu == [0.5]
    assert not hasattr(builder, "shape_material_kf")


@pytest.mark.parametrize(
    "pattern, fields, message",
    [
        ("tool", {"kf": -1}, "invalid contact kf"),
        ("tool", {"kf": float("nan")}, "invalid contact kf"),
        ("tool", {"kf": float("inf")}, "invalid contact kf"),
        ("tool", {"ke": 0}, "invalid contact ke"),
        ("tool", {"condim": 2}, "invalid contact dimension"),
        ("tool", {"point_contact": 1}, "must be a boolean"),
        ("tool", {"other": 1}, "unknown contact material field"),
        ("missing", {"kf": 1}, "matches no shape"),
    ],
)
def test_invalid_override(pattern, fields, message):
    builder = SimpleNamespace(shape_label=["tool"])
    with pytest.raises(ValueError, match=message):
        materials.apply_materials(builder, {pattern: fields})


def test_contact_flags_and_priority(monkeypatch):
    flags = SimpleNamespace(HYDROELASTIC=2)
    monkeypatch.setattr(materials, "resolve_symbol", lambda name: (flags,))
    priority = SimpleNamespace(values=None)
    builder = SimpleNamespace(
        shape_label=["tool", "table"],
        shape_flags=[3, 3],
        custom_attributes={"mujoco:geom_priority": priority},
    )
    materials.apply_materials(builder, {
        "tool": {"point_contact": True, "priority": 2},
        "table": {"point_contact": False},
    })
    assert builder.shape_flags == [1, 3]
    assert priority.values == {0: 2}
