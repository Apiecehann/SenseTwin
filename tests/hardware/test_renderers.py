"""The renderer tier: a name selects a backend, and what each backend can be asked for and given.

The two backends this tier carries are not two settings of one renderer — they are given different things — so the
tests here are about the *pair*: that a name resolves to the backend's own config, that what a backend can produce is
stated once and is true, that the combination which fails **silently** (depth beside colour on the RTX backend) is
refused instead, and that the backend whose implementation this tier supplies is the one upstream's factory builds. The
measurements behind the claims live in ``tests/integration/test_renderer_backends.py``, which needs a GPU and a scene;
nothing here builds one. The fan-out itself — one context loaded with one render product per camera, and which call
goes to which camera's product — is ``tests/deps/test_ovrtx_context.py``.

Two mounts, because the two views are what an RTX run has to be able to carry and the wrist is the one whose view
depends on a number of its own: the sheet's ``wrist`` entry sits inside the palm and states a near plane past it, and
its ``scene`` entry stands in the open air and keeps the tier's default (``docs/04-hardware`` §10). Both are read from
``examples/configs/move-cup.yml``, which is where every camera this project ships is stated.

**What a machine that never installed either RTX path still gets tested for is the point of this file's shape.** Both
RTX backends are a rendering path a machine chooses or does not (``docs/01-dependencies`` §11), so the tests that
*build* one skip where its runtime is absent — with ``pytest.importorskip`` at the moment the wheel is needed, never at
module level, so the half of a test that is about the tracer still runs — while everything that only reads the registry
is asserted on every machine: the three names, what each backend can be asked for, and the fact that an absent runtime
is answered with the path and how that path is acquired rather than with an ``ImportError`` from inside :mod:`deps`.

**The third backend's runtime is an application, so its build is refused outside one.** ``isaac_rtx`` needs a running
Isaac Sim app and not a wheel (``deps.app``), which no test process here is inside, so what is asserted about it on
every machine is the *refusal* — the same shape as the wheel's, with the route that differs. It is measured where it can
be: ``tests/integration/test_isaac_rtx_render.py`` runs only inside the app, and a run of ``tools/run_task.py`` with a
task config naming this backend is hosted by one by construction.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps.app import app_running  # noqa: E402
from deps.facts import RENDERER_PINS, RENDERER_TYPE, RuntimeProfile, capabilities, probe  # noqa: E402
from deps.pins import declared_paths  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    CAMERA_CLIPPING_RANGE,
    CAMERA_DATA_TYPES,
    WARP_RENDERER_TYPE,
    CameraMount,
    camera_cfg,
    install_lens,
)
from hardware.sensors.renderers import (  # noqa: E402
    APPEARANCE_NONE,
    APPEARANCE_STAGE,
    APPEARANCE_TRACER,
    ISAAC_RTX_DATA_TYPES,
    OVRTX_DATA_TYPES,
    RENDERERS,
    RENDERER_ISAAC_SIM,
    RENDERER_NEWTON_WARP,
    RENDERER_OVRTX,
    RENDERER_TYPES,
    WARP_DATA_TYPES,
    check_data_types,
    renderer_cfg_for,
    renderer_spec,
)
from tasks.config_file import load_task_config  # noqa: E402

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both shipped cameras. The tier carries no camera of its own, so the two mounts below are read
from there rather than written out a second time (``docs/04-hardware`` §13.1)."""

_BY_NAME = {mount.name: mount for mount in load_task_config(SHEET).sensors.resolved_mounts()}
WRIST = _BY_NAME["wrist"]
SCENE = _BY_NAME["scene"]


def test_the_tier_names_three_backends_and_the_tracer_is_the_first() -> None:
    """Order is the contract ``RENDERER_TYPES`` is read in, so the default is the name a caller gets by saying nothing.

    The tuple is both the vocabulary and the set this tier can build: every name in it has an implementation behind it,
    which is the invariant ``RENDERERS``' keys are held to here. Whether *this machine* can build one is a later
    question with its own refusals (``docs/04-hardware`` §10).
    """
    assert RENDERER_TYPES == (RENDERER_NEWTON_WARP, RENDERER_OVRTX, RENDERER_ISAAC_SIM)
    assert tuple(RENDERERS) == RENDERER_TYPES
    assert RENDERER_TYPE == RENDERER_NEWTON_WARP, "the facts module's default is the tier's"
    assert WARP_RENDERER_TYPE == RENDERER_NEWTON_WARP, "install_lens' older name for the same backend"


def test_the_registry_and_the_capability_set_name_the_same_renderers() -> None:
    """Two homes for "which renderers exist" would drift, and the one that drifts is the one nobody reads.

    ``deps.facts`` publishes a capability per renderer and cannot import ``hardware`` (the seam runs one way), so the
    names are written twice by necessity. This is the test that makes them one answer: a backend added to the registry
    without a pin, or a pin without a backend, fails here rather than being offered and never resolving
    (``docs/01-dependencies`` §11). What that table gates on is per backend and is ``deps.facts``' own statement: the
    two wheel-backed ones on their wheels, and ``isaac_rtx`` on the process being inside the app, because a class that
    resolves everywhere draws nowhere until one is running.
    """
    assert set(RENDERER_PINS) == set(RENDERER_TYPES) == set(RENDERERS)
    assert RENDERER_PINS[RENDERER_ISAAC_SIM] == "isaacsim", "the app's own pin, and the only application in the table"


def test_an_app_backed_backend_is_not_a_capability_until_the_app_is_running() -> None:
    """The capability is what this *process* provides, and an app-backed renderer provides it only inside the app.

    Asserted outside the app, which is where the suite runs: the pin is present on a machine that has the release, so a
    gate on the pin alone would publish ``renderer.isaac_rtx`` to a process that cannot draw with it and a task's
    ``requires`` would be told yes and then refused at config build. The mirror — that it *is* published inside one — is
    ``tests/integration/test_isaac_rtx_render.py``'s, and needs the app.
    """
    assert renderer_spec(RENDERER_ISAAC_SIM).path == "isaac_sim"
    assert not app_running(), "this file's own claim is about the process it runs in"
    assert RENDERER_ISAAC_SIM not in capabilities(probe(deep=False), RuntimeProfile())


def test_the_tiers_paths_are_the_ones_the_declaration_carries() -> None:
    """A backend's runtime comes from a named path, and the tier may not invent one the declaration does not have.

    This is the seam between the two halves of the choice: ``sensors: {renderer: ovrtx}`` is a task's word, and
    ``--renderers ovrtx`` is a machine's — the ``path`` field is what makes them the same word
    (``docs/01-dependencies`` §11).
    """
    assert {spec.path for spec in RENDERERS.values() if spec.path} == set(declared_paths())
    assert renderer_spec(RENDERER_NEWTON_WARP).path == "", "the tracer's runtime rides with the stack"
    assert renderer_spec(RENDERER_OVRTX).path == "ovrtx"
    assert renderer_spec(RENDERER_ISAAC_SIM).path == "isaac_sim"


def test_each_backend_builds_its_own_upstream_config() -> None:
    """Each name resolves to a config class of its own, so a caller gets a backend and not a generic object.

    Each RTX half is guarded where its runtime is: the wheel one by ``pytest.importorskip``, the app one by the process
    actually being inside an app — and the tracer's own class is asserted before either, so it is measured on every
    machine (``docs/01-dependencies`` §11).
    """
    warp = renderer_cfg_for(RENDERER_NEWTON_WARP)
    assert type(warp).__name__ == "NewtonWarpRendererCfg"
    assert warp.renderer_type == RENDERER_NEWTON_WARP
    if app_running():
        isaac = renderer_cfg_for(RENDERER_ISAAC_SIM)
        assert type(isaac).__name__ == "IsaacRtxRendererCfg"
        assert isaac.renderer_type == RENDERER_ISAAC_SIM
    pytest.importorskip("isaaclab_ov")
    ovrtx = renderer_cfg_for(RENDERER_OVRTX)
    assert type(ovrtx).__name__ == "OVRTXRendererCfg"
    assert ovrtx.renderer_type == RENDERER_OVRTX


def test_a_config_is_built_fresh_rather_than_shared() -> None:
    """An upstream config is mutable: a second camera handed the same object shares every field a caller then sets."""
    assert renderer_cfg_for(RENDERER_NEWTON_WARP) is not renderer_cfg_for(RENDERER_NEWTON_WARP)


def test_the_two_backends_differ_in_what_they_are_given() -> None:
    """The whole reason a second backend is not a flag: one is handed rays, the other reads the prim.

    ``install`` is the third difference and the one that keeps the tier above honest: the tracer's class is upstream's
    own, and the RTX backend's is not — its renderer draws one camera, so the class that carries several is this tier's.
    The *appearance* is the fourth, and it is a name rather than a flag for the same reason: the tracer's is written
    into its own model and light arrays, the app-backed RTX backend's into the stage, and a backend this tier writes
    neither into says so (``docs/04-hardware`` §9.1).
    """
    warp = renderer_spec(RENDERER_NEWTON_WARP)
    assert warp.takes_rays is True and warp.draws_appearance == APPEARANCE_TRACER and warp.install is None
    ovrtx = renderer_spec(RENDERER_OVRTX)
    assert ovrtx.takes_rays is False and ovrtx.draws_appearance == APPEARANCE_STAGE
    assert ovrtx.install == "install_ovrtx_backend"
    assert renderer_spec(RENDERER_ISAAC_SIM).draws_appearance == APPEARANCE_STAGE


def test_the_rtx_backend_is_the_class_this_tier_supplies() -> None:
    """Naming the backend installs it, and upstream's factory then builds it rather than the renderer it ships.

    The call below is the call site's own — ``camera_cfg`` builds a config through ``renderer_cfg_for`` — so this is the
    path a run takes rather than a registration the test performs itself. Building the backend is cheap by design: its
    class starts with nothing and builds an RTX renderer only when a camera arrives, which is what makes "how many" the
    backend's business. This one is about the RTX backend alone, so on a machine without that path there is nothing here
    to measure and it is skipped rather than asserting a weaker thing.
    """
    pytest.importorskip("isaaclab_ov")
    from deps.ovrtx_renderer import MultiViewOVRTXRenderer
    from isaaclab.renderers import Renderer

    config = renderer_cfg_for(RENDERER_OVRTX)
    built = Renderer(config)
    assert type(built) is MultiViewOVRTXRenderer
    assert built.cfg is config


def test_an_unknown_renderer_is_refused_by_name() -> None:
    """A misspelling is not a backend, so the message is the vocabulary — the default included."""
    with pytest.raises(ValueError, match="unknown renderer 'newton_warpx'"):
        renderer_spec("newton_warpx")
    assert "newton_warp" in str(pytest.raises(ValueError, renderer_spec, "newton_warpx").value)


def test_the_app_backed_backend_is_refused_outside_its_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """``isaac_rtx`` is carried, and its runtime is an application: outside one the refusal names *that*.

    The one thing this must not be is "unknown renderer" — the name is the tier's own and a task config may spell it —
    and the second thing it must not be is ``python tools/deps.py --renderers isaac_sim``, which is the *wheel* remedy
    and would tell a reader to install a bundle that cannot be installed here (measured: 41 uninstalls, torch among
    them). So the message names the variable and the app, and a machine with no release at all gets the same sentence
    from :func:`deps.checks`, as ``OSL-VER-001``'s remedy.
    """
    spec = renderer_spec(RENDERER_ISAAC_SIM)
    assert spec.data_types == ISAAC_RTX_DATA_TYPES
    assert spec.install is None, "upstream's own class already draws one camera per render spec"

    if app_running():
        pytest.skip("this process is inside the app, so there is no absence here to refuse")
    # Staged when the machine has the release (the app's modules import only inside one, so the refusal is real anyway)
    # and real when it does not; either way the sentence has to be the app's route rather than the wheel's.
    monkeypatch.delenv("ISAACSIM_PATH", raising=False)
    with pytest.raises(ImportError) as refused:
        renderer_cfg_for(RENDERER_ISAAC_SIM)
    message = str(refused.value)
    assert "ISAACSIM_PATH" in message and "standalone Isaac Sim release" in message
    assert "deps.py --renderers isaac_sim" not in message, "the wheel route is not how this backend's runtime arrives"
    assert "docs/01-dependencies §11" in message


def test_a_carried_backend_whose_runtime_is_absent_names_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mirror of the placeholder: a backend this tier *does* carry is still a choice, so it can be missing.

    What must not happen is ``No module named 'isaaclab_ov'`` arriving from inside :mod:`deps` for a name this tier
    itself offers: the run named the backend, so the message names the *path* that is absent and the one command that
    installs it (``docs/01-dependencies`` §11). On a machine that has the wheel the absence is staged — :mod:`deps`
    resolves that symbol lazily (PEP 562), so the monkeypatch is the thing that raises — and on one that never installed
    it the absence is real, and the same refusal has to come out of the real one.
    """
    if importlib.util.find_spec("isaaclab_ov") is not None:
        import deps

        def missing() -> None:
            raise ImportError("No module named 'isaaclab_ov'")

        monkeypatch.setattr(deps, "install_ovrtx_backend", missing)
    with pytest.raises(ImportError, match="rendering path") as refused:
        renderer_cfg_for(RENDERER_OVRTX)
    message = str(refused.value)
    assert "No module named" in message and "isaaclab_ov" in message, (
        "the underlying absence is still half the message — named as the module an import failed on, which on a machine "
        "that never installed the wheel is one of its submodules"
    )
    assert "python tools/deps.py --renderers ovrtx" in message
    assert "declared and not carried" not in message, "this one is carried: the wheel is what is missing"


def test_each_backend_produces_the_kinds_it_claims() -> None:
    assert check_data_types(RENDERER_NEWTON_WARP, ("rgb", "depth")) == ("rgb", "depth")
    assert check_data_types(RENDERER_ISAAC_SIM, ("rgb", "depth")) == ("rgb", "depth")
    assert check_data_types(RENDERER_OVRTX, ("rgb",)) == ("rgb",)


def test_the_two_rtx_backends_disagree_about_depth_and_only_one_is_refused() -> None:
    """The one silent failure the tier has is ``ovrtx``'s, and the other RTX backend does not have it.

    ``OVRTXRenderer.supported_output_types()`` lists ``DEPTH``, so the tier's usual rule — a kind the renderer does not
    publish is warned and dropped — cannot catch this, and a zero plane reaches a recording as a distance that never
    happened. ``isaac_rtx`` attaches one annotator per requested kind, so the same request there is a real plane: the
    refusal is therefore the *spec's* and not "the RTX backend's", which is why the two are asserted side by side.
    """
    assert renderer_spec(RENDERER_OVRTX).data_types == ("rgb",), "the RTX library produces one kind for one view"
    assert renderer_spec(RENDERER_ISAAC_SIM).data_types == ("rgb", "depth"), "the RTX application produces both"
    with pytest.raises(ValueError, match="cannot produce depth"):
        check_data_types(RENDERER_OVRTX, ("rgb", "depth"))
    # ... and a kind none of them produces is refused for every backend, rather than only for one of the three.
    for renderer in RENDERER_TYPES:
        with pytest.raises(ValueError, match="cannot produce normals"):
            check_data_types(renderer, ("rgb", "normals"))


def test_a_camera_asks_each_backend_for_what_it_produces() -> None:
    """Saying nothing about data types means the backend's own, so the default cannot be a pair the backend lacks.

    The tracer's half is measured on every machine; each RTX half is guarded where its runtime is — the wheel one by a
    skip, the app one by being inside the app — which leaves the machine's choice unmeasured rather than failing it
    (``docs/01-dependencies`` §11).
    """
    warp = camera_cfg(WRIST)
    assert warp.data_types == list(CAMERA_DATA_TYPES) == list(WARP_DATA_TYPES) == ["rgb", "depth"]
    assert warp.renderer_cfg.renderer_type == RENDERER_NEWTON_WARP
    if app_running():
        isaac = camera_cfg(SCENE, renderer=RENDERER_ISAAC_SIM)
        assert isaac.data_types == list(ISAAC_RTX_DATA_TYPES) == ["rgb", "depth"]
        assert isaac.renderer_cfg.renderer_type == RENDERER_ISAAC_SIM
    pytest.importorskip("isaaclab_ov")
    ovrtx = camera_cfg(SCENE, renderer=RENDERER_OVRTX)
    assert ovrtx.data_types == list(OVRTX_DATA_TYPES) == ["rgb"]
    assert ovrtx.renderer_cfg.renderer_type == RENDERER_OVRTX


def test_the_prim_states_the_mounts_optics_for_either_backend() -> None:
    """An RTX frame *is* the prim's pinhole, so the prim has to carry the mount's numbers for the view to be the mount's.

    It carries them for the tracer too, where they are the nominal fallback the installed rays replace — which is what
    makes the two backends the same camera with different optics rather than two cameras. The wrist mount's own
    *clipping range* travels with them, which is what a prim-reading backend needs to see past the palm at all. Both
    mounts are measured on the tracer here; the same two are measured again on the RTX backend wherever that path is
    installed.
    """

    def states(mount: CameraMount, renderer: str) -> None:
        cfg = camera_cfg(mount, renderer=renderer)
        assert cfg.spawn.focal_length == pytest.approx(mount.focal_length)
        assert cfg.spawn.horizontal_aperture == pytest.approx(mount.horizontal_aperture)
        assert cfg.spawn.clipping_range == pytest.approx(mount.clipping_range)
        assert (cfg.width, cfg.height) == (mount.width, mount.height)
        assert cfg.offset.pos == pytest.approx(mount.position)
        assert cfg.update_latest_camera_pose is True

    for mount in (WRIST, SCENE):
        states(mount, RENDERER_NEWTON_WARP)
    pytest.importorskip("isaaclab_ov")
    for mount in (WRIST, SCENE):
        states(mount, RENDERER_OVRTX)


def test_an_explicit_config_still_wins_over_the_name() -> None:
    """The escape hatch a spec cannot cover: a field of the backend's own config that this tier does not state.

    Compared by value rather than by identity: ``CameraCfg`` is a ``configclass``, so it deep-copies the nested
    renderer config on construction and the object handed in is not the object stored.
    """
    custom = renderer_cfg_for(RENDERER_NEWTON_WARP)
    custom.max_distance = 12.5
    built = camera_cfg(WRIST, renderer_cfg=custom).renderer_cfg
    assert built == custom
    assert built.max_distance == pytest.approx(12.5)


def test_a_camera_asked_for_a_kind_its_backend_cannot_produce_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot produce depth"):
        camera_cfg(SCENE, renderer=RENDERER_OVRTX, data_types=("rgb", "depth"))


def test_the_two_views_are_built_with_one_renderer_config_between_them() -> None:
    """Both views' configs compare equal, which is the fact the backend's own class exists for.

    Upstream's render context reuses one backend for every camera whose ``RendererCfg`` compares equal
    (``RenderContext.get_renderer``), so two views of one run share one instance by construction — and an
    ``OVRTXRenderer`` builds its render product and its camera binding for the *first* camera that initialises it. The
    tier's answer is not to make the configs differ, which would put "how many renderers does this run need" into a
    caller: it is ``spec.install``, the class that carries every camera it is handed. Measured end to end in
    ``tests/integration/test_renderer_backends.py``. RTX only, so it skips where that path was never installed.
    """
    pytest.importorskip("isaaclab_ov")
    wrist = camera_cfg(WRIST, renderer=RENDERER_OVRTX)
    scene = camera_cfg(SCENE, renderer=RENDERER_OVRTX)
    assert wrist.renderer_cfg == scene.renderer_cfg, "one config, and therefore one backend for both views"
    assert wrist.prim_path != scene.prim_path, "and the two views are told apart by where their prims are"


def test_the_wrist_mount_is_a_view_both_backends_can_be_given() -> None:
    """The mount inside the palm is the backend's hard case, and it is the *mount's* near plane that answers it.

    A tracer's rays start inside the hull and meet its far wall from behind, which back-face culling passes through; a
    camera draws the wall, which is an unlit interior at the tier's default 5 mm. So the wrist mount declares a near
    plane past the shell (the sheet's ``wrist`` entry states it) rather than being refused on one backend — the body
    stays in the stage, where it still occludes the light falling on everything else. That the frame is then a view
    rather than a plane of black is measured end to end in ``tests/integration/test_renderer_backends.py``.
    """
    assert WRIST.clipping_range[0] > SCENE.clipping_range[0], "the palm's far side is further than the default"
    assert SCENE.clipping_range == CAMERA_CLIPPING_RANGE, "a mount in the open air states nothing of its own"
    assert camera_cfg(WRIST).spawn.clipping_range == pytest.approx(WRIST.clipping_range)
    pytest.importorskip("isaaclab_ov")
    assert camera_cfg(WRIST, renderer=RENDERER_OVRTX).spawn.clipping_range == pytest.approx(WRIST.clipping_range)


def test_the_tracer_is_given_every_mount_and_the_wrist_pair_includes_the_palm() -> None:
    """Nothing refuses a set of mounts any more, on either backend: each carries every view it is handed.

    One view per camera is what an RTX render product is, and it is answered below this tier (`spec.install`); a body
    standing in front of a mount is the *mount's* own subject and is answered by the near plane it declares. So both
    views build, and the pair still differs by that plane — which is what a run with two views relies on. The tracer's
    pair is measured first, because the wrist's own near plane is what the RTX pair below repeats.
    """
    tracer_wrist = camera_cfg(WRIST)
    tracer_scene = camera_cfg(SCENE)
    assert tracer_wrist.renderer_cfg.renderer_type == tracer_scene.renderer_cfg.renderer_type == RENDERER_NEWTON_WARP
    pytest.importorskip("isaaclab_ov")
    wrist = camera_cfg(WRIST, renderer=RENDERER_OVRTX)
    scene = camera_cfg(SCENE, renderer=RENDERER_OVRTX)
    assert wrist.spawn.clipping_range[0] == pytest.approx(WRIST.clipping_range[0])
    assert scene.spawn.clipping_range[0] == pytest.approx(CAMERA_CLIPPING_RANGE[0])


def test_install_lens_still_refuses_a_backend_that_does_not_read_rays() -> None:
    """The guard is unchanged and is why the call site asks the spec first: rays handed to a prim-reading backend
    would be ignored and the frame drawn under the mount's name would be a different camera."""

    class _Renderer:
        class _Cfg:
            renderer_type = RENDERER_OVRTX

        cfg = _Cfg()

    camera = type("Camera", (), {"_render_data": object(), "_renderer": _Renderer()})()
    with pytest.raises(TypeError, match="not by 'newton_warp'"):
        install_lens(camera, WRIST)
