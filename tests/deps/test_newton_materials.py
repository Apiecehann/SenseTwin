"""Thread and cutting contact parameters retain shape identity (docs/02-tasks §14.6)."""

from types import SimpleNamespace as N
import pytest
from deps.newton_materials import apply_materials


def builder():
    return N(
        shape_label=["/W/Bulb/glass", "/W/Bulb/thread", "/W/Socket/nut"],
        shape_material_mu=[0.3, 0.01, 1.0],
        shape_material_ke=[2500.0] * 3,
        shape_material_mu_rolling=[0.01] * 3,
        custom_attributes={"mujoco:condim": N(values={0: 6, 1: 6, 2: 6})},
    )


def test_thread_override_keeps_glass_grip():
    b = builder()
    apply_materials(
        b,
        {
            "*/Bulb/thread": {"condim": 3, "mu_rolling": 0.0},
            "*/Socket/nut": {"condim": 3, "mu": 0.75, "mu_rolling": 0.0},
        },
    )
    assert b.custom_attributes["mujoco:condim"].values == {0: 6, 1: 3, 2: 3}
    assert b.shape_material_mu == [0.3, 0.01, 0.75]
    assert b.shape_material_mu_rolling == [0.01, 0.0, 0.0]


@pytest.mark.parametrize(
    "values", [{"ke": 0.0}, {"mu": -1.0}, {"condim": 2}, {"typo": 1.0}]
)
def test_invalid_material_rejected(values):
    with pytest.raises(ValueError):
        apply_materials(builder(), {"*/Bulb/thread": values})


def test_missing_shape_is_not_silently_ignored():
    with pytest.raises(ValueError, match="matches no shape"):
        apply_materials(builder(), {"*/missing": {"mu": 0.3}})


def test_point_contact_keeps_other_shapes_and_flags(monkeypatch):
    import deps.newton_materials as materials

    monkeypatch.setattr(
        materials, "resolve_symbol", lambda name: (N(HYDROELASTIC=4), None)
    )
    b = builder()
    b.shape_flags = [5, 5, 5]
    apply_materials(b, {"*/Bulb/thread": {"point_contact": True}})
    assert b.shape_flags == [5, 1, 5]
    with pytest.raises(ValueError, match="boolean"):
        apply_materials(b, {"*/Socket/nut": {"point_contact": "yes"}})
