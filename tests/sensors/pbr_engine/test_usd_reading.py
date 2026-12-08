"""Reading authored USD text into asset facts: mass, dimensions and material hints."""
from __future__ import annotations

import math
import time
from operator import itemgetter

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


def _mass(info):
    """The mass the reader reports, in kilograms."""
    return info["mass_kg"]


def _dims(info):
    """The world-space extent of the primitives, in metres."""
    return info["dims_m"]


def _volume(info):
    """The analytic primitive volume, in cubic metres."""
    return info["primitive_volume_m3"]


def _largest_dim(info):
    """The largest world-space extent, in metres."""
    return max(info["dims_m"])


def _dim_x(info):
    """The world-space X extent, in metres."""
    return info["dims_m"][0]


def _dim_z(info):
    """The world-space Z extent, in metres."""
    return info["dims_m"][2]


def _quoted_text(tmp_path):
    """A quoted string repeats physics:mass; only the attribute is authored."""
    path = tmp_path / "str.usda"
    path.write_text(
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cube "Box" {\n'
        '    string note = "physics:mass = 90"\n'
        '    float physics:mass = 0.1\n'
        '    double size = 0.1\n'
        '}\n',
        encoding="utf-8",
    )
    return path, [("mass", _mass, pytest.approx(0.1))]


def _parent_variant(tmp_path):
    """A parent variant holds a huge cube the child must not inherit."""
    path = tmp_path / "var.usda"
    path.write_text(
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Xform "P" ( variants = { string choice = "big" } ) {\n'
        '    def Cube "C" {\n'
        '        double size = 1.0\n'
        '        variantSet "choice" = {\n'
        '            "big" { def Cube "Huge" { double size = 42.0 } }\n'
        '        }\n'
        '    }\n'
        '}\n',
        encoding="utf-8",
    )
    return path, [("largest dimension", _largest_dim, pytest.approx(1.0))]


def _large_document_text():
    """A comment-padded mesh with a multiline mass and a quoted duplicate."""
    big_pts = ", ".join(
        f"({i * 0.001:.4f}, {-i * 0.0005:.4f}, 0.5)" for i in range(400))
    pad = "\n".join(f"# comment line {i}" for i in range(400))
    return (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        f'{pad}\n'
        'def Mesh "BigMesh" {\n'
        '    string customNote = "physics:mass = 999.0"\n'
        '    float physics:mass =\n'
        '        2.75\n'
        f'    point3f[] points = [{big_pts}, (1.0, 2.0, 3.0)]\n'
        '}\n'
    )


def _large_document(tmp_path):
    """A document long enough to exercise the fast number path."""
    path = tmp_path / "big.usda"
    path.write_text(_large_document_text(), encoding="utf-8")
    return path, [
        ("mass", _mass, pytest.approx(2.75)),
        ("dims[0]", _dim_x, pytest.approx(1.0, abs=1e-5)),
        ("dims[2]", _dim_z, pytest.approx(2.5, abs=1e-5)),
    ]


def _quoted_traps(tmp_path):
    """Quoted layers, comment padding and a multiline scale around the mass."""
    pad = "\n".join(f"    # pad {i}" for i in range(400))
    path = tmp_path / "tricky.usda"
    path.write_text(f'''#usda 1.0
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
    return path, [
        ("mass", _mass, pytest.approx(2.75)),
        ("dims", _dims, pytest.approx((2.0, 3.0, 4.0))),
    ]


def _rotated_cylinder(tmp_path):
    """A Z cylinder rotated 45 degrees, whose extent is unchanged."""
    path = tmp_path / "cyl_rot.usda"
    path.write_text('''#usda 1.0
(metersPerUnit = 1)
def Cylinder "c" {
    double radius = 1
    double height = 2
    float xformOp:rotateZ = 45
    uniform token[] xformOpOrder = ["xformOp:rotateZ"]
}
''', encoding="utf-8")
    return path, [("dims", _dims, pytest.approx((2.0, 2.0, 2.0)))]


def _sheared_cylinder(tmp_path):
    """A unit-determinant shear that cannot change the cylinder volume."""
    path = tmp_path / "cyl_shear.usda"
    path.write_text(
        '#usda 1.0\n(metersPerUnit = 1)\n'
        'def Cylinder "c" {\n'
        '    double radius = 1\n'
        '    double height = 2\n'
        '    matrix4d xformOp:transform = '
        '((1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))\n'
        '    uniform token[] xformOpOrder = ["xformOp:transform"]\n'
        '}\n',
        encoding="utf-8",
    )
    return path, [("volume", _volume, pytest.approx(2.0 * math.pi))]


@pytest.mark.parametrize(
    "document",
    [_quoted_text, _parent_variant, _large_document, _quoted_traps,
     _rotated_cylinder, _sheared_cylinder],
    ids=["quoted-text", "parent-variant", "large-document", "quoted-traps",
         "rotated-cylinder", "sheared-cylinder"],
)
def test_usd_reader_reads_authored_values(tmp_path, document):
    path, probes = document(tmp_path)
    info = ug.read_asset(path)
    for what, measure, expected in probes:
        assert measure(info) == expected, what


def test_solid_mass_ignores_rotation(tmp_path):
    usda_cyl0 = (
        '#usda 1.0\n(\n    metersPerUnit = 1\n)\n'
        'def Cylinder "C" {\n'
        '    double radius = 0.01\n'
        '    double height = 0.1\n'
        '}\n'
    )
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
    m0 = eg._infer_solid_mass_kg(
        b0, b0["dims_m"], "solid_cylinder", None, "steel")
    m45 = eg._infer_solid_mass_kg(
        b45, b45["dims_m"], "solid_cylinder", None, "steel")
    assert m0 == pytest.approx(math.pi * 0.01 ** 2 * 0.1 * 1000.0, rel=1e-6)
    assert m45 == pytest.approx(m0, rel=1e-6)


def test_rail_separated_board_compiles_finite_modes():
    wd = resolve_si_material("hardwood")
    board_y = BodyGeometrySpec(
        wd.name, "flat_plate", 0.5, (0.20, 0.30, 0.018), 0.018,
        "rail_supported", rail_spacing_m=0.22, rail_sep_axis=1)
    bk_y = compile_body_resonator(wd, board_y, None, [(0.0, 0.0, 0.0)])
    assert len(bk_y.frequency_hz) > 0 and np.all(np.isfinite(bk_y.frequency_hz))


def test_material_hints_borrow_one_material():
    h1 = release_materials.material_hints(
        "An elastic_rubber ball hits a stainless_steel block")
    assert (h1.get("source") == "elastic_rubber"
            and h1.get("target") == "stainless_steel")
    h2 = release_materials.material_hints("A glass bowl and spoon")
    assert h2.get("receiver") == "glass" and "source" not in h2


def _blank_text():
    """Whitespace-only text longer than the fast path threshold."""
    return " " * 4500, [("count", len, 0)]


def _exponent_like_token():
    """A plain number run whose "e2" token is not a number."""
    tricky = ("1 " * 2100) + "3 e2 4 5 6"
    return tricky, [("count", len, 2105)]


def _interrupted_list():
    """Two long number runs separated by a non-numeric token."""
    mixed = ("1.0, 2.0, " * 300) + "foo " + ("3.0, 4.0, " * 300)
    return mixed, [
        ("shape", np.shape, (1200,)),
        ("first", itemgetter(0), 1.0),
        ("last", itemgetter(-1), 4.0),
    ]


def _large_point_list():
    """Four hundred points, enough to take the fast number path."""
    points = ", ".join(
        f"({i * 0.001:.4f}, {-i * 0.0005:.4f}, 0.5)" for i in range(400))
    return points, [
        ("shape", np.shape, (1200,)),
        ("x", itemgetter(-3), pytest.approx(0.399, abs=1e-6)),
        ("z", itemgetter(-1), pytest.approx(0.5, abs=1e-6)),
    ]


@pytest.mark.parametrize(
    "parse",
    [_blank_text, _exponent_like_token, _interrupted_list, _large_point_list],
    ids=["blank-text", "exponent-token", "interrupted-list",
         "large-point-list"],
)
def test_number_parser_reads_plain_numbers(parse):
    text, probes = parse()
    values = ug.numbers(text)
    for what, measure, expected in probes:
        assert measure(values) == expected, what


def test_usd_reader_parses_large_documents_quickly(tmp_path):
    path = tmp_path / "big.usda"
    path.write_text(_large_document_text(), encoding="utf-8")
    t0 = time.perf_counter()
    ug.read_asset(path)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
