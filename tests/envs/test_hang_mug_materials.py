"""Verify the legacy hanging scene binds both products independently."""

from types import SimpleNamespace

import pytest

from sensetwin.content import daily_product_assets
from sensetwin.envs.sim2real_bench import tasks_3d
from sensetwin.sim.backends import newton_materials


def _builder():
    return SimpleNamespace(
        shape_label=[
            "/env_0/CeramicMug/bottom",
            "/env_0/CeramicMug/wall_1",
            "/env_0/CeramicMug/handle_2",
            "/env_1/MugRack/post",
            "/env_1/MugRack/peg_0_tip",
            "/env_1/Table/base",
        ],
        shape_material_mu=[3.0] * 6,
        shape_material_mu_rolling=[0.0001] * 6,
        shape_material_mu_torsional=[0.005] * 6,
        custom_attributes={"mujoco:condim": SimpleNamespace(values={})},
    )


@pytest.mark.parametrize(
    "options, length, dimension",
    [
        ({}, 5e-5, 6),
        ({"rolling_mm": 0}, 0, 3),
        ({"rolling_mm": 0.025}, 2.5e-5, 6),
        ({"rolling_mm": 0.05}, 5e-5, 6),
        ({"rolling_mm": 0.10}, 1e-4, 6),
    ],
)
def test_hanging_contacts(monkeypatch, options, length, dimension):
    bindings = []
    monkeypatch.setattr(newton_materials, "bind_materials", bindings.append)
    monkeypatch.setattr(daily_product_assets, "build_product", lambda *a: "")
    monkeypatch.setattr(
        daily_product_assets,
        "mug_geometry",
        lambda variant: {"aperture": (0, 0, 0)},
    )
    monkeypatch.setattr(tasks_3d, "rigid_cfg", lambda *a, **kw: None)
    task = tasks_3d.task_3d_02_hang_mug(**options)
    assert bindings == []
    task.build_entities()
    builder = _builder()
    (materials,) = bindings
    newton_materials.apply_materials(builder, materials)
    dimensions = builder.custom_attributes["mujoco:condim"].values
    assert dimensions == dict.fromkeys(range(5), dimension)
    assert builder.shape_material_mu == [3.0] * 6
    assert builder.shape_material_mu_rolling == [length] * 5 + [0.0001]
    assert builder.shape_material_mu_torsional == [1.01e-5] * 5 + [0.005]


def test_hanging_sweep_rejects_unlisted_values():
    with pytest.raises(ValueError, match="mm"):
        tasks_3d.task_3d_02_hang_mug(rolling_mm=-1)
