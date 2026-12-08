"""Reading authored USD text into asset facts: mass, dimensions and material hints."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg
from sensetwin.sensors.audio.pbr_engine import release_materials
from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def test_a_quoted_attribute_is_not_read_as_a_value(tmp_path):
    usda_str = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cube "Box" {\n'
        '    string note = "physics:mass = 90"\n'
        '    float physics:mass = 0.1\n'
        '    double size = 0.1\n'
        '}\n'
    )
    p_str = tmp_path / "str.usda"
    p_str.write_text(usda_str, encoding="utf-8")
    assert ug.read_asset(p_str)["mass_kg"] == pytest.approx(0.1)


def test_a_parent_variant_does_not_override_a_child_value(tmp_path):
    usda_var = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Xform "P" ( variants = { string choice = "big" } ) {\n'
        '    def Cube "C" {\n'
        '        double size = 1.0\n'
        '        variantSet "choice" = {\n'
        '            "big" { def Cube "Huge" { double size = 42.0 } }\n'
        '        }\n'
        '    }\n'
        '}\n'
    )
    p_var = tmp_path / "var.usda"
    p_var.write_text(usda_var, encoding="utf-8")
    assert max(ug.read_asset(p_var)["dims_m"]) == pytest.approx(1.0)


def test_a_rotated_cylinder_keeps_its_mass(tmp_path):
    usda_cyl0 = '#usda 1.0\n(\n    metersPerUnit = 1\n)\ndef Cylinder "C" {\n    double radius = 0.01\n    double height = 0.1\n}\n'
    usda_cyl45 = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cylinder "C" {\n'
        '    double radius = 0.01\n'
        '    double height = 0.1\n'
        '    float xformOp:rotateZ = 45\n'
        '    uniform token[] xformOpOrder = ["xformOp:rotateZ"]\n'
        '}\n'
    )
    (tmp_path / "c0.usda").write_text(usda_cyl0, encoding="utf-8")
    (tmp_path / "c45.usda").write_text(usda_cyl45, encoding="utf-8")
    b0 = ug.read_asset(tmp_path / "c0.usda")
    b45 = ug.read_asset(tmp_path / "c45.usda")
    b0["density_kg_m3"] = 1000.0
    b45["density_kg_m3"] = 1000.0
    m0 = eg._infer_solid_mass_kg(b0, b0["dims_m"], "solid_cylinder", None, "steel")
    m45 = eg._infer_solid_mass_kg(b45, b45["dims_m"], "solid_cylinder", None, "steel")
    assert m0 == pytest.approx(math.pi * 0.01 ** 2 * 0.1 * 1000.0, rel=1e-6)
    assert m45 == pytest.approx(m0, rel=1e-6)


def test_a_rail_separated_along_y_compiles_inside_the_board():
    wd = resolve_si_material("hardwood")
    board_y = BodyGeometrySpec(wd.name, "flat_plate", 0.5, (0.20, 0.30, 0.018), 0.018, "rail_supported", rail_spacing_m=0.22, rail_sep_axis=1)
    bk_y = compile_body_resonator(wd, board_y, None, [(0.0, 0.0, 0.0)])
    assert len(bk_y.frequency_hz) > 0 and np.all(np.isfinite(bk_y.frequency_hz))


def test_material_hints_borrow_one_material_without_inventing_a_source():
    h1 = release_materials.material_hints("An elastic_rubber ball hits a stainless_steel block")
    assert h1.get("source") == "elastic_rubber" and h1.get("target") == "stainless_steel"
    h2 = release_materials.material_hints("A glass bowl and spoon")
    assert h2.get("receiver") == "glass" and "source" not in h2


def test_a_large_point_list_takes_the_fast_number_path():
    big_pts = ", ".join(f"({i * 0.001:.4f}, {-i * 0.0005:.4f}, 0.5)" for i in range(400))
    arr = ug.numbers(big_pts)
    assert arr.shape == (1200,)
    assert arr[-3] == pytest.approx(0.399, abs=1e-6)
    assert arr[-1] == pytest.approx(0.5, abs=1e-6)


def test_a_non_numeric_token_does_not_truncate_a_number_list():
    mixed = ("1.0, 2.0, " * 300) + "foo " + ("3.0, 4.0, " * 300)
    arr_mixed = ug.numbers(mixed)
    assert arr_mixed.shape == (1200,)
    assert arr_mixed[0] == 1.0 and arr_mixed[-1] == 4.0


def test_a_large_document_reads_a_multiline_mass_attribute(tmp_path):
    big_pts = ", ".join(f"({i * 0.001:.4f}, {-i * 0.0005:.4f}, 0.5)" for i in range(400))
    pad = "\n".join(f"# comment line {i}" for i in range(400))
    usda_large = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        f'{pad}\n'
        'def Mesh "BigMesh" {\n'
        '    string customNote = "physics:mass = 999.0"\n'
        '    float physics:mass =\n'
        '        2.75\n'
        f'    point3f[] points = [{big_pts}, (1.0, 2.0, 3.0)]\n'
        '}\n'
    )
    p = tmp_path / "big.usda"
    p.write_text(usda_large, encoding="utf-8")
    t0 = time.perf_counter()
    info = ug.read_asset(p)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert info["mass_kg"] == pytest.approx(2.75)
    assert info["dims_m"][0] == pytest.approx(1.0, abs=1e-5)
    assert info["dims_m"][2] == pytest.approx(2.5, abs=1e-5)


def test_usda_number_parser_returns_nothing_for_blank_text():
    from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug

    assert len(ug.numbers(" " * 4500)) == 0


def test_usda_number_parser_counts_every_plain_number():
    from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug

    tricky = ("1 " * 2100) + "3 e2 4 5 6"
    assert len(ug.numbers(tricky)) == 2105


def test_usda_multiline_attributes_survive_quoted_traps(tmp_path):
    from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug

    # Quoted traps, >8 KiB multiline attrs, blank/corrupt fast-path numbers
    p_usd = tmp_path / "tricky.usda"
    pad = "\n".join(f"    # pad {i}" for i in range(400))
    p_usd.write_text(f'''#usda 1.0
(metersPerUnit = 1)
def Xform "Root" {{
    string note = """
    points = [(8, 8, 8)]
    float3 xformOp:scale = (9, 9, 9)
    """
    asset ref = @foo}}bar.usd@
    string single = '}}'
    def Cube "Active" (
        documentation = "active = false"
    ) {{
        {pad}
        float physics:mass =

            2.75
        double size = 1
        float3 xformOp:scale = (
            2,
            3,
            4
        )
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }}
}}
''', encoding="utf-8")

    du = ug.read_asset(p_usd)
    assert du["mass_kg"] == pytest.approx(2.75)
    assert du["dims_m"] == pytest.approx((2.0, 3.0, 4.0))


def test_rotated_cylinder_keeps_its_diameter(tmp_path):
    from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug

    # Rotated Z cylinder keeps exact diameter 2.0
    p_cyl = tmp_path / "cyl_rot.usda"
    p_cyl.write_text('''#usda 1.0
(metersPerUnit = 1)
def Cylinder "c" {
    double radius = 1
    double height = 2
    float xformOp:rotateZ = 45
    uniform token[] xformOpOrder = ["xformOp:rotateZ"]
}
''', encoding="utf-8")

    dc_rot = ug.read_asset(p_cyl)
    assert dc_rot["dims_m"] == pytest.approx((2.0, 2.0, 2.0))


def test_unit_determinant_shear_keeps_exact_cylinder_volume(tmp_path):
    from sensetwin.sensors.audio.pbr_engine import usd_geometry as ug

    # Unit-det shear keeps exact volume 2*pi
    p_shear = tmp_path / "cyl_shear.usda"
    p_shear.write_text('''#usda 1.0
(metersPerUnit = 1)
def Cylinder "c" {
    double radius = 1
    double height = 2
    matrix4d xformOp:transform = ((1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    uniform token[] xformOpOrder = ["xformOp:transform"]
}
''', encoding="utf-8")

    assert ug.read_asset(p_shear)["primitive_volume_m3"] == pytest.approx(2.0 * math.pi)
