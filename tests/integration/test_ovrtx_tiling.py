"""What a tiled ``RenderProduct`` is, measured — the fact this tier's two-view support is designed around.

An ovrtx ``RenderProduct`` may name several cameras, and RTX splits the output frame into one tile per camera. That is
the pattern the ovrtx *Tiled Rendering* example uses, and it is the first thing to reach for when a run wants two views
drawing at once. It cannot carry **this** tier's two views, and the reason is not the API but what a product *is*: one
camera state, taken from the first camera the product lists. The optics are part of that state and so is the near/far
plane — and the wrist view exists only because its mount starts seeing at **57.4 mm** (the ``clipping_range`` the
shipped ``wrist`` entry states, ``examples/configs/move-cup.yml``, `docs/04-hardware` §13.1) while the scene view states
none and therefore starts at 5 mm (``hardware.sensors.camera.CAMERA_CLIPPING_RANGE``).

Each test here builds a probe scene of cameras that differ in **one** thing, renders each camera alone and then the two
in one product, and reads which camera's state each tile was drawn with. The scenes are the ovrtx wheel's own test scene
(``ovrtx/tests/docs/data``): a logo over a plane, which fills a frame — a camera pointed at empty sky would make a 16 mm
and a 40 mm lens nearly identical images and prove nothing. Four products per render and no more: measured, a scene with
six render products made this ovrtx version misattribute its own outputs, so the tests stay well inside that.

The consequence for the tier — **one context with one render product per camera**, in ``deps/ovrtx_renderer.py`` — is
designed from what is measured here: the tiled product is what a shared context may *not* use, and the last test here is
what it may. That both views of the task's own scene then render is
``tests/integration/test_renderer_backends.py``.

**usd-core's plugin registry is built first, and that is not tidiness.** Importing ``ovrtx`` points
``PXR_PLUGINPATH_NAME`` at the USD the runtime bundles, and a process that builds a ``Usd.Stage`` after that can no
longer find usd-core's package resolvers — measured, ``Usd.Stage.CreateInMemory()`` then fails with "Could not find
plugin for package resolver Usd_UsdzResolver". So this file imports ``pxr`` before it imports ``ovrtx``, or running it
beside the scene-building tests in one process breaks them rather than itself. ``deps/ovrtx_renderer.py`` does the same,
for the same reason, on the run path.
"""

from __future__ import annotations

import os
from pathlib import Path

# ovrtx bundles its own USD and refuses to load beside a usd-core of the same major.minor; isaaclab_ov sets this too.
os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("pxr")
from pxr import Usd  # noqa: E402, F401  # before ovrtx imports, which is the whole point

ovrtx = pytest.importorskip("ovrtx")

from deps.ovrtx_lifetime import destroy_renderer  # noqa: E402
from deps.ovrtx_renderer import device_guard  # noqa: E402

pytestmark = pytest.mark.slow

TILE = 512
"""One tile's width and height [px]. Two cameras in a product `2 * TILE` wide are two tiles side by side."""

WARMUP = 20
"""Frames rendered before the one that is read, so texture streaming and path tracing have settled ``-``."""

DATA = Path(ovrtx.__file__).parent / "tests" / "docs" / "data"
BASE = DATA / "ovrtx-test-base-no-light.usda"
LIGHT = DATA / "ovrtx-test-base-light.usda"


def _require_cuda() -> None:
    """Skips unless a CUDA device is visible, which is what the RTX runtime needs."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")


def _camera(name: str, *, focal: float, x: float, near: float, y: float = 80.0, z: float = 0.0) -> str:
    """One camera aimed at the test scene's logo, with the one field a test wants to differ written out."""
    return f"""    def Camera "{name}"
    {{
        float2 clippingRange = ({near}, 1000000)
        float focalLength = {focal}
        float horizontalAperture = 36
        float verticalAperture = 20.25
        double3 xformOp:translate = ({x}, {y}, {z})
        double3 xformOp:rotateYXZ = (-90, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateYXZ"]
    }}"""


def _product(name: str, cameras: tuple[str, ...]) -> str:
    """One ``RenderProduct`` naming the cameras in the order they should tile left to right."""
    rel = ", ".join(f"<{path}>" for path in cameras)
    return f"""    def RenderProduct "{name}"
    {{
        rel camera = [{rel}]
        token omni:rtx:background:source:type = "domeLight"
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        rel orderedVars = [</Render/Vars/LdrColor>]
        uniform int2 resolution = ({TILE * len(cameras)}, {TILE})
    }}"""


def _scene(cameras: str, products: dict[str, tuple[str, ...]]) -> str:
    """A stage that references the wheel's base scene, adds the cameras, and defines one product per case."""
    defined = "\n".join(_product(name, cams) for name, cams in products.items())
    return f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
    subLayers = [
        @{LIGHT}@
    ]
    upAxis = "Y"
)

def Xform "World" (
    prepend references = @{BASE}@
)
{{
{cameras}
}}

def Scope "Render"
{{
{defined}
    def "Vars"
    {{
        def RenderVar "LdrColor"
        {{
            uniform string sourceName = "LdrColor"
        }}
    }}
}}
"""


def _render(scene: str, tmp_path: Path, products: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Renders one stage's products and returns each product's frame as ``(h, w, 3)`` ``int16``.

    The context is built, used and dropped inside :func:`~deps.ovrtx_renderer.device_guard`, because this file builds
    its own — the wheel's, not the tier's — and the runtime's device is the box's: a context appearing or disappearing
    inside a peer's use of that device is what corrupts it, and the suite's two workers are two peers
    (``docs/01-dependencies`` §11).
    """
    stage = tmp_path / "tiled.usda"
    stage.write_text(scene, encoding="utf-8")
    with device_guard():
        renderer = ovrtx.Renderer()
        try:
            images = _render_images(renderer, stage, products)
        finally:
            destroy_renderer(renderer)
    return images


def _render_images(renderer, stage, products):
    """Drop frame and mapped-output references before destroying the renderer."""
    renderer.open_usd(str(stage))
    paths = {f"/Render/{name}" for name in products}
    for _ in range(WARMUP):
        renderer.step(render_products=set(paths), delta_time=1.0 / 60.0)
    stepped = renderer.step(render_products=set(paths), delta_time=1.0 / 60.0)
    images: dict[str, np.ndarray] = {}
    for name in products:
        output = stepped[f"/Render/{name}"]
        assert output.frames, f"the product {name} produced no frame"
        frame = output.frames[-1]
        assert "LdrColor" in frame.render_vars, f"the product {name} produced {list(frame.render_vars)}"
        var = frame.render_vars["LdrColor"].map(device=ovrtx.Device.CPU)
        images[name] = np.from_dlpack(var).copy()[..., :3].astype(np.int16)
        var.unmap()
    return images


def _tile(image: np.ndarray, index: int) -> np.ndarray:
    """Returns one tile of a tiled frame, counting from the left."""
    return image[:, index * TILE : (index + 1) * TILE]


def _difference(first: np.ndarray, second: np.ndarray) -> float:
    """Mean absolute difference between two frames, in units of 255 [-]; the same-camera noise floor is under 1."""
    return float(np.abs(first - second).mean())


@pytest.fixture()
def base_scene() -> None:
    """Skips unless the ovrtx wheel's own test scene is where its package ships it."""
    for path in (BASE, LIGHT):
        if not path.exists():
            pytest.skip(f"the ovrtx test scene is not installed at {path}")
    _require_cuda()


def test_a_tiled_product_draws_every_tile_through_its_first_cameras_clipping_range(
    base_scene: None, tmp_path: Path
) -> None:
    """The near plane is the product's, not the tile's — which is what rules tiling out for a wrist beside a scene.

    Two cameras with the same lens four units apart, one starting to see at 1 unit and one at 300: alone they are two
    different pictures, because the second sees past everything the first is looking at. In one product, listed either
    way round, **both** tiles come back drawn with the near plane of whichever camera is listed first. Measured: the two
    solos read **111.3** and **216.2** of 255, **105.0** apart; ``[shallow, deep]`` gives a second tile **14.8** from
    the shallow solo against **105.0** from the deep one, and ``[deep, shallow]`` gives **0.0** and **105.0** the other
    way. Each tile is asserted against the camera it is *nearer*, which is the claim — "drawn with the first camera's
    plane" — rather than against a chosen margin, and the two solos' distance apart is what makes that readable.
    """
    cameras = "\n".join(
        (
            _camera("Shallow", focal=40.0, x=0.0, near=1.0),
            _camera("Deep", focal=40.0, x=4.0, near=300.0),
        )
    )
    products = {
        "SoloShallow": ("/World/Shallow",),
        "SoloDeep": ("/World/Deep",),
        "ShallowDeep": ("/World/Shallow", "/World/Deep"),
        "DeepShallow": ("/World/Deep", "/World/Shallow"),
    }
    images = _render(_scene(cameras, products), tmp_path, tuple(products))
    shallow, deep = images["SoloShallow"], images["SoloDeep"]
    apart = _difference(shallow, deep)
    assert apart > 50.0, f"the near plane only moved the picture {apart:.1f}/255 apart, too little to read a tile by"

    # Listed shallow first: the second tile is the *deep* camera's pose, drawn with the shallow camera's near plane.
    second = _tile(images["ShallowDeep"], 1)
    assert _difference(second, shallow) < _difference(second, deep), (
        "the second tile followed its own camera's near plane rather than the product's first camera's"
    )
    # Listed deep first: the same, the other way round — so the plane follows the position in the list, not the camera.
    second = _tile(images["DeepShallow"], 1)
    assert _difference(second, deep) < _difference(second, shallow), (
        "the second tile followed its own camera's near plane rather than the product's first camera's"
    )
    # ... and the first tile is its own camera's picture, which is what makes a tile's *order* readable at all.
    assert _difference(_tile(images["ShallowDeep"], 0), shallow) < 5.0
    assert _difference(_tile(images["DeepShallow"], 0), deep) < 5.0


def test_a_tiled_product_draws_every_tile_through_its_first_cameras_lens(base_scene: None, tmp_path: Path) -> None:
    """The lens is the product's too, and the tiles are laid out in the order the product lists them.

    Three cameras: ``A`` at 40 mm at the origin of the row, ``C`` at 16 mm eighty units along it, and ``D`` at 40 mm one
    unit past ``C`` — so what ``C``'s tile *would* look like if it were drawn through the first camera's lens is a frame
    that exists and can be compared against. Measured, listed ``[A, C]``: the left tile is **0.7** from A's own render
    and **82.6** from C's, and the right tile is **1.6** from ``D`` against **27.1** from ``C`` — C's pose through A's
    lens. ``C`` and ``D`` are 27.4 apart, so the comparison has something to bite on that the near-plane case's 105.0
    does not need.
    """
    cameras = "\n".join(
        (
            _camera("A", focal=40.0, x=0.0, near=1.0),
            _camera("C", focal=16.0, x=80.0, near=1.0),
            _camera("D", focal=40.0, x=81.0, near=1.0),
        )
    )
    products = {
        "SoloA": ("/World/A",),
        "SoloC": ("/World/C",),
        "SoloD": ("/World/D",),
        "PairAC": ("/World/A", "/World/C"),
    }
    images = _render(_scene(cameras, products), tmp_path, tuple(products))
    a, c, d = images["SoloA"], images["SoloC"], images["SoloD"]
    assert _difference(a, c) > 50.0, "the two lenses only framed 50/255 apart, too little to read a tile by"
    assert _difference(c, d) < _difference(a, c), "D is C's pose through A's lens, so it must be the nearer of the two"

    left, right = _tile(images["PairAC"], 0), _tile(images["PairAC"], 1)
    assert _difference(left, a) < _difference(left, c), "the first tile is not the first camera's own render"
    assert _difference(right, d) < _difference(right, c), (
        "the second tile was drawn through its own camera's lens rather than the first camera's"
    )


def test_one_context_draws_two_single_camera_products_through_their_own_cameras(
    base_scene: None, tmp_path: Path
) -> None:
    """The shape the tier's shared context is built on: several products, each naming exactly one camera.

    A tiled product cannot carry two mounts because it carries one camera state; **two products in one context can**,
    and that is what ``deps/ovrtx_renderer.py`` loads — one stage, one product per camera, so one RTX context per run
    instead of one per view. What is measured here is that each product still draws its own camera and not the other's,
    against the strictest control this file has: the **same camera rendered in a context of its own**, built by a second
    ``ovrtx.Renderer``.

    The two cameras are the near-plane pair above, so the pictures are **more than 50** of 255 apart and a swapped
    product is unmistakable. The claim asserted is that each product's frame is within this file's own same-camera
    margin, **5.0**, of its camera's own-context render, and at least five times nearer that than the other camera's —
    a relation between measurements rather than a margin chosen here.
    """
    cameras = "\n".join(
        (
            _camera("Shallow", focal=40.0, x=0.0, near=1.0),
            _camera("Deep", focal=40.0, x=4.0, near=300.0),
        )
    )
    pair = {"SoloShallow": ("/World/Shallow",), "SoloDeep": ("/World/Deep",)}
    together = _render(_scene(cameras, pair), tmp_path, tuple(pair))
    alone = {
        "SoloShallow": _render(
            _scene(cameras, {"SoloShallow": ("/World/Shallow",)}), tmp_path, ("SoloShallow",)
        )["SoloShallow"],
        "SoloDeep": _render(_scene(cameras, {"SoloDeep": ("/World/Deep",)}), tmp_path, ("SoloDeep",))["SoloDeep"],
    }

    separation = _difference(together["SoloShallow"], together["SoloDeep"])
    assert separation > 50.0, f"the two cameras are only {separation:.1f}/255 apart, too near alike to read this by"
    for own_name, other_name in (("SoloShallow", "SoloDeep"), ("SoloDeep", "SoloShallow")):
        own = _difference(together[own_name], alone[own_name])
        crossed = _difference(together[own_name], alone[other_name])
        assert own < 5.0, (
            f"{own_name} in the two-product context is {own:.2f}/255 from the same camera's own context, which is "
            f"more than this file's same-camera margin"
        )
        assert crossed > 5.0 * own, (
            f"{own_name} is {crossed:.2f}/255 from the other camera against {own:.2f}/255 from its own, so the "
            f"product it is drawn through is not the one it was given"
        )


@pytest.mark.parametrize("mode", ["normal", "mapped-error", "cycle"])
def test_render_outputs_release_the_context_inside_its_device_guard(tmp_path, monkeypatch, mode):
    """Output handles retain the renderer even after the local name is deleted."""
    from contextlib import contextmanager
    from types import SimpleNamespace as N

    held = [False]
    destroyed = []

    @contextmanager
    def guard():
        held[0] = True
        try:
            yield
        finally:
            held[0] = False

    class Var:
        def __init__(self, renderer):
            self.renderer = renderer
            self.array = np.zeros((2, 2, 4), dtype=np.uint8)

        def map(self, **kwargs):
            if mode == "mapped-error":
                raise ValueError("mapping failed")
            return self

        def unmap(self):
            pass

        def __dlpack__(self, **kwargs):
            return self.array.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return self.array.__dlpack_device__()

    class Renderer:
        def __init__(self):
            self.live = True
            if mode == "cycle":
                self.cycle = self

        def open_usd(self, path):
            pass

        def step(self, render_products, **kwargs):
            return {
                path: N(frames=[N(render_vars={"LdrColor": Var(self)})])
                for path in render_products
            }

        def __del__(self):
            if self.live:
                destroyed.append(held[0])
                self.live = False

    monkeypatch.setattr(ovrtx, "Renderer", Renderer)
    monkeypatch.setitem(globals(), "device_guard", guard)
    if mode == "mapped-error":
        with pytest.raises(ValueError, match="mapping failed"):
            _render("", tmp_path, ("A", "B"))
    else:
        images = _render("", tmp_path, ("A", "B"))
        assert set(images) == {"A", "B"}
    assert destroyed == [True]
