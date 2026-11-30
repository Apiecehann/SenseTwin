"""Model files: the suffix rule, the refusals, and what a converted URDF/MJCF actually contains.

A conversion is only worth having if what comes out is *spawnable*, so these tests do not stop at "a file appeared":
they read the converted stage back and assert the three things a spawner and Newton's importer both need — an
articulation root, one rigid body per link, and joints named after the source. The MJCF case carries a texture,
because that is the half of "load my model" that is easy to lose silently: the converter copies the image into the
payload and references it through a ``UsdUVTexture`` with ``primvars:st`` UVs, which is exactly the pair Newton's Warp
tracer samples (docs/03-assets §5).

Everything here is a real conversion of a fixture written into ``tmp_path``; there is no mock, because the thing under
test *is* the third-party converter's output.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from deps.models import (
    MODEL_FORMATS,
    MODEL_SUFFIXES,
    ModelConversionError,
    ModelFormatError,
    convert_model,
    converter_for,
    model_format,
)

pxr = pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402



TWO_LINK_URDF = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial>
      <mass value="0.5"/>
      <origin xyz="0 0 0.05"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
    <visual><geometry><cylinder radius="0.02" length="0.1"/></geometry></visual>
    <collision><geometry><cylinder radius="0.02" length="0.1"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0 0.05"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="1"/>
  </joint>
</robot>
"""

QUAD_OBJ = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n"

TEXTURED_MJCF = """<mujoco model="textured">
  <compiler meshdir="{meshdir}" texturedir="{texturedir}"/>
  <asset>
    <texture name="checker" type="2d" file="checker.png"/>
    <material name="painted" texture="checker" rgba="1 1 1 1"/>
    <mesh name="quad" file="quad.obj"/>
  </asset>
  <worldbody>
    <body name="panel">
      <geom name="panel_geom" type="mesh" mesh="quad" material="painted"/>
      <freejoint/>
    </body>
  </worldbody>
</mujoco>
"""


def _png(width: int, height: int) -> bytes:
    """Builds a minimal valid PNG, so the fixture needs no imaging library [bytes]."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = b"".join(b"\x00" + bytes((255, 0, 0, 255)) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.fixture()
def urdf(tmp_path: Path) -> Path:
    """A two-link URDF with primitive geometry only, so the fixture needs no mesh files."""
    path = tmp_path / "two_link.urdf"
    path.write_text(TWO_LINK_URDF, encoding="utf-8")
    return path


@pytest.fixture()
def mjcf(tmp_path: Path) -> Path:
    """An MJCF whose only geom is a textured quad: the case that must not lose its texture."""
    (tmp_path / "quad.obj").write_text(QUAD_OBJ, encoding="utf-8")
    (tmp_path / "checker.png").write_bytes(_png(4, 4))
    path = tmp_path / "textured.xml"
    path.write_text(TEXTURED_MJCF.format(meshdir=tmp_path.as_posix(), texturedir=tmp_path.as_posix()))
    return path


def _layers(directory: Path) -> list[Path]:
    """Returns every USD layer the converter wrote under *directory*."""
    return sorted(path for path in directory.rglob("*") if path.suffix in (".usda", ".usd", ".usdc"))


def _prims(directory: Path):
    """Yields ``(layer, prim)`` for every prim of every layer under *directory*."""
    for layer in _layers(directory):
        stage = Usd.Stage.Open(str(layer))
        for prim in stage.Traverse():
            yield layer, prim


def _texture_references(directory: Path):
    """Yields ``(layer, prim, attribute, relative path)`` for every image a material input points at.

    An image reference is the one thing that cannot be faked: the converter has to have copied the file *and*
    authored a path to it, and a payload without the copy resolves to a broken reference that only fails at draw time.
    """
    suffixes = (".png", ".jpg", ".jpeg", ".exr", ".tga")
    for layer, prim in _prims(directory):
        for attribute in prim.GetAttributes():
            value = attribute.Get()
            if isinstance(value, Sdf.AssetPath) and value.path.lower().endswith(suffixes):
                yield layer, prim, attribute.GetName(), value.path


# ---------------------------------------------------------------------------- the suffix rule


def test_the_suffix_rule_is_the_format_rule():
    """`.urdf` is a URDF; `.xml` and `.mjcf` are MJCF — a URDF is XML too, so the extension decides."""
    assert model_format("a/b/robot.urdf") == "urdf"
    assert model_format("ROBOT.URDF") == "urdf"
    assert model_format("scene.xml") == "mjcf"
    assert model_format("humanoid.mjcf") == "mjcf"
    assert set(MODEL_SUFFIXES.values()) == set(MODEL_FORMATS)


def test_an_unknown_suffix_names_the_ones_that_exist():
    """A refusal that does not say what would have worked makes the caller read the source."""
    with pytest.raises(ModelFormatError) as refusal:
        model_format("thing.stl")
    message = str(refusal.value)
    assert ".stl" in message
    assert ".urdf" in message and ".mjcf" in message and ".xml" in message


def test_a_path_with_no_suffix_is_refused_by_what_it_lacks():
    with pytest.raises(ModelFormatError) as refusal:
        model_format("model")
    assert "no suffix" in str(refusal.value)


def test_a_format_that_is_not_declared_is_refused_by_converter_for():
    with pytest.raises(ModelFormatError) as refusal:
        converter_for("physx")
    assert "physx" in str(refusal.value) and "urdf" in str(refusal.value)


def test_every_declared_format_has_a_converter_that_is_installed():
    """The pin table declares these two; this is the same claim, resolved rather than believed."""
    for fmt in MODEL_FORMATS:
        assert converter_for(fmt).__name__ == "Converter"


def test_a_missing_source_is_refused_before_any_converter_runs(tmp_path: Path):
    with pytest.raises(ModelConversionError) as refusal:
        convert_model(tmp_path / "absent.urdf", tmp_path / "out")
    assert "no model file" in str(refusal.value)


# ---------------------------------------------------------------------------- what a conversion contains


def test_a_urdf_converts_into_a_spawnable_articulation(urdf: Path, tmp_path: Path):
    """The three things a spawner needs: a root layer, an articulation root, and named joints."""
    usd = Path(convert_model(urdf, tmp_path / "out"))

    assert usd.is_file() and usd.suffix == ".usda"
    assert usd.parent == tmp_path / "out", "the root layer sits in the directory that was asked for"
    assert len(_layers(usd.parent)) > 1, "the payload layers come with it, or the root layer is a stub"

    applied = {str(prim.GetPath()): prim.GetAppliedSchemas() for _layer, prim in _prims(usd.parent)}
    assert any("PhysicsArticulationRootAPI" in schemas for schemas in applied.values()), "no articulation root"
    assert sum(1 for schemas in applied.values() if "PhysicsRigidBodyAPI" in schemas) == 2, "two links, two bodies"
    joints = {prim.GetName() for _layer, prim in _prims(usd.parent) if prim.IsA(UsdPhysics.Joint)}
    assert "hinge" in joints, f"the URDF's own joint name is what a task addresses: {sorted(joints)}"


def test_a_mjcf_converts_and_carries_its_texture(mjcf: Path, tmp_path: Path):
    """The texture is copied into the payload *and* referenced, next to UVs on the mesh.

    That pair — a resolvable image and ``primvars:st`` — is what Newton's Warp tracer samples, so losing either one here
    would lose the paint on a model that plainly has some. The failure mode is nasty because it is silent: a correctly
    shaped, correctly placed object that draws in one flat colour.
    """
    usd = Path(convert_model(mjcf, tmp_path / "out"))
    directory = usd.parent

    references = list(_texture_references(directory))
    assert references, "no material input points at an image"
    for _layer, prim, attribute, relative in references:
        # The reference is authored in the payload layer, so it is relative to that layer rather than to the directory
        # the caller asked for; the file has to be somewhere inside the conversion either way.
        wanted = relative.replace("\\", "/").lstrip("./")
        found = [path for path in directory.rglob("*") if path.is_file() and path.as_posix().endswith(wanted)]
        assert found, f"{prim.GetPath()}.{attribute} points at {relative}, which is not inside the conversion"

    uv_meshes = [
        prim
        for _layer, prim in _prims(directory)
        if prim.GetAttribute("primvars:st") is not None or prim.GetAttribute("primvars:st:indices") is not None
    ]
    assert uv_meshes, "the mesh carries no texture coordinates, so the texture could never be sampled"


def test_a_converted_urdf_is_reproducible(urdf: Path, tmp_path: Path):
    """Two conversions of the same bytes produce the same layer names, so a cache entry is not a lottery."""
    first = sorted(path.relative_to(Path(convert_model(urdf, tmp_path / "a")).parent).as_posix() for path in _layers(tmp_path / "a"))
    second = sorted(
        path.relative_to(Path(convert_model(urdf, tmp_path / "b")).parent).as_posix() for path in _layers(tmp_path / "b")
    )
    assert first == second


def test_public_converter_class_preserves_its_usd_asset_path_result(urdf: Path, tmp_path: Path):
    result = converter_for("urdf")(comment="public interface").convert(str(urdf), str(tmp_path / "direct"))
    assert isinstance(result, Sdf.AssetPath)
    assert result.authoredPath
    assert Usd.Stage.Open(result.authoredPath)
