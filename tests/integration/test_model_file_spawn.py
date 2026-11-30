"""A converted model file reaches Newton's model, with its joints and its texture.

The unit tests hold the conversion and the cache. This one holds the *end* of the path, because "the framework can load
URDF/MJCF" is a claim about the simulator rather than about a file appearing: a converted layer that no importer can
read would pass every test in `tests/deps` and still be a model nobody can spawn.

The scene build reaches Newton through `NewtonManager.instantiate_builder_from_stage`, which hands the whole stage to
`ModelBuilder.add_usd`. Handing the converted root layer to the same call is the same import for that asset, one layer
earlier: what is asserted is the bodies, the joints and the texture that come out of it.

``newton`` is imported here rather than through ``deps`` for the same reason the camera tests import ``warp``: this
file is *about* the seam's far side, and the framework's own modules are the ones held to the import rule.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

from assets.models import converted_usd_path  # noqa: E402
from deps.models import MODEL_FORMATS, converter_for  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def converters_available():
    """Required converters must resolve in their worker, never be skipped for absence in main."""
    for fmt in MODEL_FORMATS:
        converter_for(fmt)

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

TEXTURED_MJCF = """<mujoco model="textured">
  <compiler meshdir="{directory}" texturedir="{directory}"/>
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
    """A minimal valid PNG, so the fixture needs no imaging library."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    rows = b"".join(b"\x00" + bytes((255, 0, 0, 255)) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.fixture()
def cache(tmp_path: Path) -> Path:
    """A cache root of its own, so a test never reads or writes the repository's."""
    return tmp_path / "cache"


def test_a_converted_urdf_becomes_two_bodies_and_a_named_joint(tmp_path: Path, cache: Path):
    """The whole point, measured on the importer the scene build uses."""
    source = tmp_path / "two_link.urdf"
    source.write_text(TWO_LINK_URDF, encoding="utf-8")
    usd = converted_usd_path(source, root=cache)

    builder = newton.ModelBuilder(up_axis="Z")
    builder.add_usd(usd)
    model = builder.finalize()

    assert model.body_count == 2, f"two links, {model.body_count} bodies"
    assert model.joint_count >= 2, "the URDF's own joint, plus the root it is attached to the world with"
    labels = " ".join(model.body_label)
    assert "base" in labels and "arm" in labels, f"the link names survive the conversion: {labels}"


def test_a_converted_mjcf_keeps_its_texture_and_uvs(tmp_path: Path, cache: Path):
    """The texture is not decoration: it is the difference between a painted object and a grey one.

    Newton's ``Mesh`` carries ``texture`` and ``uvs``, and the Warp tracer samples them when
    ``NewtonWarpRendererCfg.enable_textures`` is on (it defaults to ``True``). So a model file's texture reaches the
    camera only if it survives conversion *and* the importer — which is what this measures.

    **The declared importer makes two shapes of one geom, and the second is the visual one.** Measured: the panel's
    mesh arrives as ``panel_geom`` and ``panel_geom_visual`` — a ``CONVEX_MESH`` collider and a ``MESH`` beside it —
    where the line this branch started from made one shape of a geom. That is the same importer change
    `docs/04-hardware` §9 measures on the play scene, and both shapes carry the map here, so this picks the visual one
    out **by name** rather than by position: what a camera reads is the shape the renderer draws, and a case that read
    row 0 would go on passing if the two swapped places.
    """
    (tmp_path / "quad.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
        "f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    (tmp_path / "checker.png").write_bytes(_png(4, 4))
    source = tmp_path / "textured.xml"
    source.write_text(TEXTURED_MJCF.format(directory=tmp_path.as_posix()), encoding="utf-8")
    usd = converted_usd_path(source, root=cache)

    builder = newton.ModelBuilder(up_axis="Z")
    builder.add_usd(usd)
    model = builder.finalize()

    labels = list(model.shape_label)
    assert model.shape_count == 2, f"a collider and the visual mesh beside it: {labels}"
    visual = next((index for index, name in enumerate(labels) if name.endswith("_visual")), None)
    assert visual is not None, f"the importer states no visual shape for the panel's geom: {labels}"
    mesh = model.shape_source[visual]
    assert mesh.texture, "the texture the MJCF names did not reach the mesh"
    assert Path(mesh.texture).is_file(), f"the mesh points at a texture that is not there: {mesh.texture}"
    assert mesh.uvs is not None, "a texture with no UVs is a texture the tracer cannot sample"
