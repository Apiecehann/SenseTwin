"""The renderer a camera renders with: the backends this tier carries, by name.

Module 04's renderer half, next to :mod:`hardware.sensors.camera` and :mod:`hardware.sensors.rays`. A camera is a mount
and a lens; **what turns that into pixels is a renderer**, and upstream's own field selects it —
``CameraCfg.renderer_cfg``, whose ``renderer_type`` upstream's factory maps to a backend package
(``isaaclab.renderers.renderer``). This module is the one place that says which of those backends this framework
carries, what each is *given*, and what each can therefore draw (``docs/04-hardware`` §10).

**A name is the contract, and no caller branches on one.** A :class:`RendererSpec` is what a caller reads instead: the
config the backend is built from, **how a stated lens reaches it**, **which** appearance it draws — the tracer's arrays,
the stage's own lights and materials, or none at all — and the output kinds it actually produces. Adding a backend is a
row here plus its declaration in ``docs/01-dependencies`` — never an ``if`` in a tool.

**The two backends are not two settings of one renderer; they are given different things.**

* ``newton_warp`` — Newton's Warp ray tracer. It does not generate rays: it is handed one origin and one direction per
  pixel (:mod:`hardware.sensors.rays`), so **any** of the lens' eight projections renders natively, and the mount's own
  lens is what the frame is drawn through. It shades from its own light arrays and the model's per-shape colours, which
  is what :mod:`hardware.sensors.appearance` writes into.
* ``ovrtx`` — ``isaaclab_ov``'s RTX backend: Omniverse RTX as a **library**, with no app in the path. It reads the
  **camera prim**, so its optics are the prim's pinhole and a re-lensed mount is a lens it cannot be *told* about — it is
  delivered as **pixels** instead: the prim is authored with the covering pinhole that contains the mount's frame and the
  frame is resampled into the mount's lens before anything reads it (:data:`LENS_RESAMPLE`, ``docs/04-hardware`` §12). It
  shades from the USD's own materials and lights, so there is no tracer state to write an appearance into.

**The published output kinds are the backend's own, and they are not symmetric.** ``newton_warp`` produces colour and
depth; ``ovrtx`` produces **one AOV per render product**, so a view of it is colour. ``OVRTXRenderer`` nevertheless
advertises ``DEPTH`` in ``supported_output_types()`` — the advertisement is not the behaviour, and a depth plane
allocated on its word is a plane of zeros. :func:`check_data_types` is therefore the refusal, and it is deliberately
*here* rather than in the caller: it is the fact about a backend that this module owns.

**Every backend here carries every view it is given, and each does it its own way.** The Warp tracer is *handed* a ray
grid per camera, so one instance of it draws them all. The RTX backend's own renderer is not built that way: it makes
one render product for the **first** camera that initialises it, and upstream's render context hands one instance to
every camera whose config compares equal — which is why this tier owns that backend's class
(:attr:`RendererSpec.install`). That class is the run's **one RTX context**, loaded from one exported stage with **one
render product per camera** in it, so a second view is a second product rather than a second context — and a product
that named several cameras would not do instead, because a product carries one camera state and the tier's two mounts
differ in theirs (``docs/04-hardware`` §10, §13.1). So **no set of mounts is refused here**: how many products a set of
views costs is the backend's business and not a caller's. The other half of drawing the stage is that a body can stand
between a mount and the scene — the tier's wrist mount is inside the palm — and that is the *mount's* subject rather
than this module's: its near plane starts past the body it is bolted inside (the shipped ``wrist`` entry's 57.4 mm near
plane), which leaves the body in the stage where it still occludes the light falling on everything else. Both are
measured in ``docs/04-hardware`` §10.

**The third backend is hosted by an application rather than by a library.** ``isaac_rtx`` is Isaac Sim's own renderer:
it reads the camera prim the way ``ovrtx`` does, and what makes it a different kind of backend is that it draws through
a *running Kit application* — Replicator's annotators, the settings manager and the RTX Hydra engine are that app's, so
a process that has not started one cannot render with it at all (``deps.app``). Its runtime is the ``isaac_sim`` path,
which is a standalone release on the machine rather than a package in this environment, so a run that names it is
started again inside the app before a scene is built (``docs/01-dependencies`` §11). What that buys is the one output
kind ``ovrtx`` cannot produce: **Isaac Sim fills a real depth plane beside the colour**, so this backend publishes the
tracer's own pair rather than the RTX library's single kind (``docs/04-hardware`` §10).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sensetwin.sim.install.pins import Pin, application_note, pins_of_path

__all__ = [
    "APP_BACKED_RENDERERS",
    "APPEARANCE_NONE",
    "APPEARANCE_STAGE",
    "APPEARANCE_TRACER",
    "ISAAC_RTX_DATA_TYPES",
    "LENS_NONE",
    "LENS_RAYS",
    "LENS_RESAMPLE",
    "OVRTX_DATA_TYPES",
    "RENDERERS",
    "RENDERER_ISAAC_SIM",
    "RENDERER_NEWTON_WARP",
    "RENDERER_OVRTX",
    "RENDERER_TYPES",
    "WARP_DATA_TYPES",
    "RendererSpec",
    "check_data_types",
    "renderer_cfg_for",
    "renderer_spec",
]

RENDERER_NEWTON_WARP: str = "newton_warp"
"""The Warp ray tracer's ``RendererCfg.renderer_type``: the default, and the one whose frames carry depth [-].

It is the backend every number in this repository was measured with, and the one ``docs/04-hardware`` §4 and §9 are
written against — a frame is drawn through the mount's own rays, and the light rig and per-shape paint are written into
its model.
"""

RENDERER_OVRTX: str = "ovrtx"
"""``isaaclab_ov``'s RTX backend's ``RendererCfg.renderer_type`` [-]: a second backend, opt-in.

:data:`RENDERER_NEWTON_WARP` stays the default. This one is for a frame that should be shaded the way RTX shades it —
the USD's materials, its lights, its dome — at the cost of the depth plane. A stated lens it is *not* told about: the
prim renders a covering pinhole wide enough to contain the mount's frame and the frame is resampled into the mount's
lens, so the picture is the mount's at the cost of sampling the mount's centre from fewer rendered pixels
(``docs/04-hardware`` §12).
**It draws every view through one RTX context, one render product each**, which is what :attr:`RendererSpec.install` is
for: this tier supplies the class upstream's factory returns, and that class loads one stage with a product per camera,
so a run states how many **views** it wants and never how many render products or contexts that takes. It is also the
backend a mount's own near plane exists for: it draws the body the mount is bolted inside, where the tracer draws past
it.
"""

RENDERER_ISAAC_SIM: str = "isaac_rtx"
"""Isaac Sim's own RTX renderer's ``RendererCfg.renderer_type`` [-]: the third backend, hosted by an application.

Upstream's ``isaaclab_physx.renderers.IsaacRtxRendererCfg`` — ``renderer_type="isaac_rtx"`` — draws through a running
Isaac Sim app, so a process has to be started inside one before this backend can be built at all
(``deps.app``, ``docs/01-dependencies`` §11). It is *Isaac Sim's* renderer and not a second setting of ``ovrtx``: that
one is Omniverse RTX as a library with no app in the path, and the two disagree about what they produce — this backend
fills a depth plane beside the colour, and ``ovrtx`` resolves a single render var and cannot (``docs/04-hardware`` §10).
"""

RENDERER_TYPES: tuple[str, ...] = (RENDERER_NEWTON_WARP, RENDERER_OVRTX, RENDERER_ISAAC_SIM)
"""Every backend this tier carries [-], in the order it offers them: the default first.

The vocabulary a config may use and the set this tier can build are deliberately the same tuple: every name here has an
implementation behind it, so a name outside it is a typo and a name inside it is a backend. Whether *this machine* can
build one is a different question with a different answer — ``ovrtx`` and ``isaac_rtx`` both need a runtime a machine
chooses to install, and the refusal for a machine that has not is :func:`renderer_cfg_for`'s.
"""

ISAAC_RTX_DATA_TYPES: tuple[str, ...] = ("rgb", "depth")
"""What Isaac Sim's RTX backend produces for one view [-]: colour and depth, the tracer's own pair.

**The one place the two RTX backends differ in kind rather than in shading.** ``ovrtx`` resolves a single render var per
render product, so a depth request there is a plane of zeros and is refused; this backend attaches one annotator per
requested kind, so colour and depth are produced together and the depth plane is real (``docs/04-hardware`` §10).
"""

WARP_DATA_TYPES: tuple[str, ...] = ("rgb", "depth")
"""What the Warp ray tracer produces for one view [-]: colour and depth, and it is the tier's own pair.

``depth`` is ray-hit distance in metres and is produced *beside* the colour, in the same render pass.
"""

OVRTX_DATA_TYPES: tuple[str, ...] = ("rgb",)
"""What the RTX backend produces for one view [-]: colour alone.

Not a setting of the other backend's pair — ``isaaclab_ov`` resolves **one** render var from the requested kinds, so
``("rgb", "depth")`` declares the colour var and no depth var. See :func:`check_data_types`.
"""


@dataclass(frozen=True, slots=True)
class RendererSpec:
    """One backend: how it is built, what it is given, and what it can therefore draw.

    Attributes:
        name: The backend's name [-], i.e. ``RendererCfg.renderer_type``.
        symbol: The ``deps`` symbol that builds this backend's config class, resolved on first use so that importing
            this module costs nothing and a machine without the RTX wheel can still import it.
        lens: **How a stated lens reaches this backend**, one of :data:`LENS_RAYS` (the mount's own ray grid is
            installed into it, :func:`hardware.sensors.camera.install_lens`), :data:`LENS_RESAMPLE` (it draws a
            *covering pinhole* the prim can state and the frame is resampled into the mount's lens,
            :func:`hardware.sensors.camera.install_resample`), or :data:`LENS_NONE` for a backend that can be told
            neither — a statement is then refused rather than drawn and ignored (``docs/04-hardware`` §11, §12).
        draws_appearance: **Where** this backend reads the light rig and the per-shape paint a run states, one of
            :data:`APPEARANCE_TRACER` (the tracer's own arrays, :mod:`hardware.sensors.appearance`),
            :data:`APPEARANCE_STAGE` (the stage's own lights and materials,
            :mod:`hardware.sensors.stage_appearance`), or :data:`APPEARANCE_NONE` for a backend that reads neither — a
            statement is then refused rather than drawn and ignored (``docs/04-hardware`` §9.1).
        install: The ``deps`` symbol that installs this backend's own class into upstream's renderer factory, or
            ``None`` for a backend upstream already builds the way this tier needs. Read by :func:`renderer_cfg_for`,
            which is where this tier builds a backend's config and therefore the last moment before upstream's factory
            would import and cache a class of its own (``deps.ovrtx_renderer``, ``docs/04-hardware`` §10).
        data_types: The output kinds this backend produces for one view [-], in the order a frame is asked for them.
            Empty for a backend that produces no frame at all, which no backend here does: a kind is refused against
            this tuple rather than against what the backend's own class advertises (see :func:`check_data_types`).
        path: The optional dependency path this backend's runtime comes from — ``ovrtx`` or ``isaac_sim`` — or empty
            for a backend whose runtime rides with the stack. It is what a refusal can name, and it is the same string
            ``deps.pins`` tags those pins with, so a test can prove the two tables agree
            (``docs/01-dependencies`` §11).
        why: One sentence for a reader who has only the name in front of them.
    """

    name: str
    symbol: str
    lens: str
    draws_appearance: str
    install: str | None
    data_types: tuple[str, ...]
    why: str
    path: str = ""

    @property
    def takes_rays(self) -> bool:
        """Whether the mount's own ray grid is what this backend is given [-]; see :attr:`lens`.

        The older name for one of the three routes, kept because it is the question a call site asks when it is about to
        hand a renderer a ray grid. A backend that *resamples* is not given rays either — so this is ``False`` there
        too, and a caller that means "can a lens be asked for at all" reads :attr:`lens`.
        """
        return self.lens == LENS_RAYS


LENS_RAYS: str = "rays"
"""The lens a **tracer** is given: one origin and one direction per pixel, installed into its render data [-].

Any of the lens' eight projections renders natively this way, because a ray tracer does not generate its rays. Written
by :func:`hardware.sensors.camera.install_lens`.
"""

LENS_RESAMPLE: str = "resample"
"""The lens a **prim-reading** backend draws by resampling: it renders a covering pinhole, and the frame is moved into
the mount's lens in the buffer it lives in [-].

The route :mod:`hardware.sensors.camera` implements for ``ovrtx`` — a lens the prim cannot state is delivered as pixels
rather than refused — and the one this field is a name for, so a caller asks the backend instead of testing its name
(``docs/04-hardware`` §12).
"""

LENS_NONE: str = ""
"""The lens no backend of this tier draws: neither a ray grid nor a resample [-].

``isaac_rtx`` is this today: it reads the camera prim the way ``ovrtx`` does, and it fills a **depth plane** beside its
colour, so resampling its frame is a different measurement that has not been taken (§11, §10.3). A stated lens beside it
is refused rather than drawn and ignored."""


APPEARANCE_TRACER: str = "tracer"
"""The appearance a **tracer** draws: the five light arrays and the per-shape colour rows of its own model [-].

Written by :mod:`hardware.sensors.appearance`, which is where the reasons are: the tracer's light is its own, its rig
is an array rather than a prim, and the paint is a row in ``model.shape_color``.
"""

APPEARANCE_STAGE: str = "usd"
"""The appearance a **prim-reading renderer** draws: the stage's own lights and materials [-].

Written by :mod:`hardware.sensors.stage_appearance`. The same draws — a rig, a paint, a map, a sky — land here as
``UsdLux`` prims and shading networks, and **a light prim has to exist before the camera renders**: an episode's draw
changes attributes on prims the scene built, which is the difference this backend's appearance has from the tracer's.
"""

APPEARANCE_NONE: str = ""
"""The appearance no backend of this tier draws: an RTX library that reads the USD's own materials and lights [-].

``ovrtx`` is this today: nothing in this tier writes or measures an appearance into its scene, so a stated rig, paint or
sky beside it is refused rather than silently drawing the asset's own (``docs/04-hardware`` §9.1)."""


RENDERERS: Mapping[str, RendererSpec] = {
    RENDERER_NEWTON_WARP: RendererSpec(
        name=RENDERER_NEWTON_WARP,
        symbol="NewtonWarpRendererCfg",
        lens=LENS_RAYS,
        draws_appearance=APPEARANCE_TRACER,
        install=None,
        data_types=WARP_DATA_TYPES,
        why="Newton's Warp ray tracer: drawn through the mount's own rays, shaded by the tracer's own light",
    ),
    RENDERER_OVRTX: RendererSpec(
        name=RENDERER_OVRTX,
        symbol="OVRTXRendererCfg",
        lens=LENS_RESAMPLE,
        draws_appearance=APPEARANCE_STAGE,
        install="install_ovrtx_backend",
        data_types=OVRTX_DATA_TYPES,
        why="Omniverse RTX: drawn through the camera prim's pinhole, shaded from the USD's own materials and lights",
        path="ovrtx",
    ),
    RENDERER_ISAAC_SIM: RendererSpec(
        name=RENDERER_ISAAC_SIM,
        symbol="IsaacRtxRendererCfg",
        lens=LENS_NONE,
        draws_appearance=APPEARANCE_STAGE,
        install=None,
        data_types=ISAAC_RTX_DATA_TYPES,
        why=(
            "Isaac Sim's RTX renderer: drawn through the camera prim inside a running app, shaded from the USD's own "
            "materials and lights, and the only RTX backend here that fills a depth plane"
        ),
        path="isaac_sim",
    ),
}
"""The backends, keyed by name [-]. :data:`RENDERER_TYPES` is these keys in the order they are offered."""


def renderer_spec(name: str) -> RendererSpec:
    """Returns the backend a name selects, or refuses the name.

    The one place that knows which backends exist, so a task config that names one that does not is refused when it is
    built rather than when a frame is first drawn — and a tool cannot quietly render through a backend nobody declared.

    Args:
        name: A backend name, one of :data:`RENDERER_TYPES`.

    Returns:
        That backend's spec.

    Raises:
        ValueError: If the name is not one this tier knows. Whether the *machine* can build it is a different question
            and a later one: what refuses that is :func:`renderer_cfg_for`, which is where a backend is built.
    """
    spec = RENDERERS.get(name)
    if spec is None:
        raise ValueError(
            f"unknown renderer {name!r}; this tier knows {', '.join(RENDERER_TYPES)} "
            f"({RENDERER_NEWTON_WARP} is the default)"
        )
    return spec


def _app_pin(spec: RendererSpec) -> Pin | None:
    """Returns the pin whose runtime is an *application*, when this backend is hosted by one, or ``None``.

    Derived from the declaration rather than spelled here, so a second app-backed backend needs no change in this
    module: a backend is hosted by an application exactly when a pin of its rendering path sets
    :attr:`deps.pins.Pin.app`. That derivation is what the refusal below rests on, and it is deliberately not left to
    an ``ImportError``: the app's config class is reachable from this environment *without* the app (the backend package
    imports its renderer lazily), so a run that named it would otherwise build a camera and fail at the first frame
    instead of at the statement that chose it.
    """
    if not spec.path:
        return None
    for pin in pins_of_path(spec.path):
        if pin.app:
            return pin
    return None


APP_BACKED_RENDERERS: tuple[str, ...] = tuple(name for name, spec in RENDERERS.items() if _app_pin(spec) is not None)
"""The backends whose runtime is an application, in :data:`RENDERER_TYPES` order [-].

Read by an entry point to decide whether a run has to be *started inside* one before anything is imported
(:func:`deps.app.ensure`), which is why it is derived here rather than named: a fourth backend with an application
behind it is one row in this table and no change in a tool. Empty on a machine whose tier has no such backend, which is
what makes the entry point's call free there.
"""


def _refuse_missing_runtime(name: str, spec: RendererSpec, exc: Exception, pin: Pin | None) -> ImportError:
    """Returns the refusal for a backend whose runtime is not on this machine, and says how to get it.

    A backend this tier carries can still be absent, because its runtime is a choice a machine makes, and the two RTX
    paths are not procured the same way — so one refusal cannot name one remedy. ``ovrtx`` is a wheel a package manager
    installs; ``isaac_rtx`` is a standalone application that is *downloaded* and pointed at, and a run has to be started
    inside it, which is why that half of the sentence names the variable rather than a command
    (``deps.pins.application_note``, ``docs/01-dependencies`` §11). What both halves have in common is that the reader
    is told which path is missing instead of getting ``No module named 'isaaclab_ov'`` from inside :mod:`deps`.

    Built rather than raised so the caller keeps its ``raise ... from None`` and the traceback does not name a module
    the reader never asked for.
    """
    if pin is not None:
        return ImportError(
            f"the {name!r} renderer's runtime could not be loaded ({type(exc).__name__}: {exc}), and it is the "
            f"{spec.path!r} rendering path: {application_note(pin)}"
        )
    return ImportError(
        f"the {name!r} renderer's runtime is not installed ({type(exc).__name__}: {exc}). It comes from the "
        f"{spec.path!r} rendering path — `python tools/deps.py --renderers {spec.path}` installs it "
        f"(docs/01-dependencies §11)"
    )


def renderer_cfg_for(name: str) -> Any:
    """Returns a new upstream renderer config for a backend, ready to hand to a camera.

    A fresh object per call rather than a shared one: an upstream config is mutable, and a second camera handed the
    same object would share every field a caller then set on it.

    **A backend this tier owns is installed here.** ``spec.install`` names a :mod:`deps` function — for ``ovrtx``, the
    one that points upstream's factory at the class which is that run's one RTX context, with a render product per
    camera in it (``deps.ovrtx_renderer``). This function is the call site because it is where a run's backend is
    chosen, so it runs before any camera of that backend exists and before upstream's factory could import and cache a
    class of its own; after that, a second registration under the same key is an error rather than a replacement. A
    backend with no installer is upstream's class and nothing happens.

    **A backend whose runtime is absent is refused here rather than resolved.** Both RTX backends are opt-in, so a
    machine that chose neither has no symbol for :mod:`deps` to hand back, and the choice is answered with the path that
    is missing and how that path is procured instead of an ``ImportError`` from four modules down
    (``docs/01-dependencies`` §11). An **app-backed** backend is refused one step earlier and for a sharper reason: its
    config class resolves in any process, so the question is not whether the symbol is there but whether *this process*
    is inside the application that gives it something to draw with. That check is this tier's and not the stack's,
    because a camera built outside the app would fail at its first frame rather than at the statement that chose it.
    Only ``ImportError`` is caught below it: that is what a missing module or an unresolvable symbol raises, where a
    name in this module's own table that :mod:`deps` has never heard of stays an ``AttributeError``, because that is a
    bug here rather than a machine that chose nothing.

    Resolved through :mod:`deps` on first use, so this module imports on a machine where the RTX wheel is absent even
    though naming that backend would fail.

    Args:
        name: A backend name, one of :data:`RENDERER_TYPES`.

    Returns:
        The backend's ``RendererCfg``.

    Raises:
        ValueError: If the name is not one this tier knows, or the installer finds the backend already registered to a
            different class.
        ImportError: If the backend's runtime is absent — a wheel that is not installed, or an application this process
            is not inside. The message names the rendering path and how that path is acquired, because the alternative
            is an ``ImportError`` raised inside :mod:`deps` about a module the caller never heard of.
    """
    import sensetwin.sim.backends as deps

    spec = renderer_spec(name)
    pin = _app_pin(spec)
    if pin is not None:
        # Imported rather than read off `deps`: a submodule is an attribute of its package only once something has
        # imported it, and this is the one place that needs the application's own module. `deps.__getattr__` resolves
        # upstream *symbols* rather than submodules, so `deps.app` is an AttributeError for a caller that never imported
        # it — a config that names this backend and is *built* without a run around it (`docs/01-dependencies` §11).
        import sensetwin.sim.install.app as application

        if not application.app_running():
            raise ImportError(
                f"the {name!r} renderer draws through an application and this process is not inside one: "
                f"{application_note(pin)} — a run that names this backend is started again inside the app by its own task "
                f"config, which is where a run states its renderer (`--task-config`, docs/04-hardware §10)"
            )
    try:
        if spec.install is not None:
            getattr(deps, spec.install)()
        return getattr(deps, spec.symbol)()
    except ImportError as exc:
        raise _refuse_missing_runtime(name, spec, exc, pin) from None


def check_data_types(name: str, data_types: Sequence[str]) -> tuple[str, ...]:
    """Returns the output kinds a backend is asked for, refusing a kind it cannot produce.

    **The refusal is the point, and it is not the tier's usual one.** Elsewhere a kind a renderer does not publish is
    *warned and dropped*, because the renderer says so through ``supported_output_types()``. The ``ovrtx`` backend
    advertises ``DEPTH`` and does not draw it: ``isaaclab_ov`` resolves a single render var per render product, so a
    view that asks for colour *and* depth is given the colour var alone and a depth buffer that stays ``0.0`` m at every
    pixel. A silently-zero plane is worse than a missing one — it is a distance that never happened, and it reaches a
    recording and a dataset as data. So a combination the backend cannot produce is refused here.

    **The kinds are the spec's and not the backend class's advertisement**, which is the same rule one level up: a
    backend's own ``supported_output_types()`` is what it *could* write, and what this tier may ask of it is a decision
    this table makes (``ovrtx``'s ``DEPTH`` is the case that proves the two differ).

    Args:
        name: A backend name, one of :data:`RENDERER_TYPES`.
        data_types: The output kinds asked for [-], e.g. ``("rgb", "depth")``.

    Returns:
        The same kinds, as a tuple, in the order asked for.

    Raises:
        ValueError: If the name is not one this tier knows, or a kind cannot be produced beside the others.
    """
    spec = renderer_spec(name)
    asked = tuple(str(kind) for kind in data_types)
    unsupported = [kind for kind in asked if kind not in spec.data_types]
    if unsupported:
        with_depth = ", ".join(f"{backend} ({', '.join(RENDERERS[backend].data_types)})" for backend in RENDERER_TYPES)
        raise ValueError(
            f"renderer {name!r} cannot produce {', '.join(unsupported)}: it produces {', '.join(spec.data_types)} for "
            f"one view. This tier's backends produce {with_depth} — and a frame with depth in it is what "
            f"{RENDERER_ISAAC_SIM} and the default {RENDERER_NEWTON_WARP} are for (docs/04-hardware §10)"
        )
    return asked
