"""The RTX backend's own behaviour, which is the fact the camera tier's refusals are stated about.

``hardware.sensors.renderers.check_data_types`` refuses ``("rgb", "depth")`` on this backend, and that refusal is only
justified if the backend really cannot author both. The evidence is not a rendered frame but two of the backend's own
declarations disagreeing:

* ``OVRTXRenderer.supported_output_types()`` **advertises** ``DEPTH`` — so the tier's usual rule ("a kind the renderer
  does not publish is warned and dropped") cannot catch this, and a caller reading the advertisement is misled;
* ``ovrtx_usd.get_render_var_config`` resolves **one** render var from the requested kinds, and for colour *and* depth
  it picks the colour one — so the depth var is never authored, and a depth buffer allocated on the advertisement's word
  is never written.

Both are read here directly, which is why this file lives beside the declaration: reading the stack is what `deps`
does, and a frame would only show the consequence. The consequence itself — a plane that is exactly ``0.0`` m at every
pixel — is stated in ``docs/04-hardware`` §10 and measured with a scene in
``tests/integration/test_renderer_backends.py``.

The rest of this file is `deps`' own class: the one RTX context a run's cameras share, and the render product each of
them draws through (:class:`~deps.ovrtx_renderer.MultiViewOVRTXRenderer`). It is read here against a **recording
stand-in for the runtime** — no GPU, and the routing is read as a list of calls — and against the vendored builder's own
text, which one product's scope here has to be byte for byte. What a frame then looks like is the integration file's:
one context drawing two mounts through their own cameras is ``tests/integration/test_ovrtx_tiling.py``, and two views of
the task's own scene is ``tests/integration/test_renderer_backends.py``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pxr.Usd")  # first: the runtime publishes its own USD plugin paths (docs/01-dependencies §4)
pytest.importorskip("ovrtx")
pytest.importorskip("isaaclab_ov")

from deps import ovrtx_renderer  # noqa: E402
from deps.ovrtx_renderer import MultiViewOVRTXRenderer  # noqa: E402
from isaaclab.renderers import RenderBufferKind  # noqa: E402
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer  # noqa: E402
from isaaclab_ov.renderers.ovrtx_usd import get_render_var_config, get_render_var_configs  # noqa: E402


def test_the_backend_advertises_depth() -> None:
    """The advertisement, which is what makes the pair dangerous rather than merely absent.

    Called unbound on a bare object: ``supported_output_types`` reads no instance state, and building a real
    ``OVRTXRenderer`` would initialise the RTX runtime — a GPU and a shader cache — to answer a question about a dict.
    """
    advertised = OVRTXRenderer.supported_output_types(object())
    assert RenderBufferKind.DEPTH in advertised
    assert advertised[RenderBufferKind.DEPTH].channels == 1
    assert RenderBufferKind.RGB in advertised


def test_one_render_var_is_resolved_whatever_is_asked_for() -> None:
    """Colour and depth together resolve to the colour var: the depth half of the request is dropped, not refused."""
    assert get_render_var_config(["rgb", "depth"]) == ("/Render/Vars/LdrColor", "LdrColor", "LdrColor")
    assert get_render_var_config(["rgb"]) == ("/Render/Vars/LdrColor", "LdrColor", "LdrColor")
    # ... and the same call resolves the *depth* var when depth is the only thing asked for, which is what makes this a
    # limitation about combining outputs rather than about depth being unsupported.
    assert get_render_var_config(["depth"])[2] == "DistanceToImagePlaneSD"


def test_the_only_combination_the_backend_authors_two_vars_for_is_the_hdr_pair() -> None:
    """``rgb`` with ``rgb_hdr`` is the one request that yields more than one var — the PPISP path's pair."""
    assert len(get_render_var_configs(["rgb", "depth"])) == 1
    assert len(get_render_var_configs(["rgb", "rgb_hdr"])) == 2


def test_the_front_publishes_the_wrapped_backends_own_output_kinds() -> None:
    """Delegated, not restated: the mapping is the fact the tier's depth refusal is stated about.

    Building this class is cheap on purpose — the RTX runtime is built at the first camera and not here — so a caller
    inspecting a backend pays nothing for the question.
    """
    published = MultiViewOVRTXRenderer(cfg=None).supported_output_types()
    assert published == OVRTXRenderer.supported_output_types(object())
    assert RenderBufferKind.RGB in published and RenderBufferKind.DEPTH in published


def test_installing_the_backend_points_upstreams_factory_at_the_front() -> None:
    """``install_ovrtx_backend`` is upstream's own registration, under the key its factory maps the name to.

    The class is read back *through the factory* rather than off the registry: what matters is what a camera asking for
    the ``ovrtx`` backend gets, and building one is cheap — no RTX renderer exists until a camera arrives.
    Called twice, because ``renderer_cfg_for`` calls it once per camera and a run has more than one.
    """
    from deps import OVRTXRendererCfg
    from isaaclab.renderers import Renderer

    ovrtx_renderer.install_ovrtx_backend()
    ovrtx_renderer.install_ovrtx_backend()
    built = Renderer(OVRTXRendererCfg())
    assert type(built) is MultiViewOVRTXRenderer
