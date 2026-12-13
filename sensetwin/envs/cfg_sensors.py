"""The sensor block a run declares, and the lens a camera prim can state exactly.

:class:`SensorsCfg` is the one place a sensor is defined (`docs/envs/README.md`): the entries a run carries, the
run-wide statements that resolve against them, and the reads the environment, the scene builder and the recording go
through. It is separate from :mod:`tasks.cfg_cameras` because the entries are the statements a sheet makes, while the
observation group there is the MDP-facing shape they derive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from sensetwin.sim.backends import ObservationTermCfg as ObsTerm, configclass
from sensetwin.sensors.tactile.backends.newton_pad import PAD_COUPLING_PROXY
from sensetwin.sensors.vision.camera import CAMERA_KIND, CameraMount, camera_mounts
from sensetwin.sensors.tactile.gel import PadSpec
from sensetwin.sensors.kinds import ROLE_OBSERVE, ROLE_RECORD, SensorCfg
from sensetwin.sensors.vision.lens import MODE_PERSPECTIVE
from sensetwin.sensors.vision.renderers import RENDERER_NEWTON_WARP, RendererSpec, renderer_spec
from sensetwin.sensors.tactile.tactile import TACTILE_KIND, pad_spec
from sensetwin.envs.cfg_cameras import CameraObsCfg
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sim.audio.config import AudioSourceCfg
from sensetwin.envs.mdp.cameras import camera_frames

@configclass
class SensorsCfg:
    """Every sensor a run carries: one entry each, each naming its own kind and stating what it is.

    **This is the one place a sensor is defined** (`docs/envs/README.md`). An entry is a
    :class:`sensetwin.sensors.kinds.SensorCfg` — its own name, the kind it is, the role this run gives it, and the fields
    that kind declares — and this block is the list of them plus the statements that are *run-wide* rather than per
    sensor: the backend a camera whose entry names none renders with, and a lens stated for every camera at once.

    **A sensor a task does not declare does not exist.** An empty block is a scene with no camera and nothing but the
    state, which is a state a task may be in (§12), and the kit's scene is written from this block by
    :func:`tasks.kit.bind_sensors` — one scene entity per entry, named by the entry's own kind.

    **The camera half is read through this block and keeps its own vocabulary.** :attr:`views`, :attr:`mounts`,
    :attr:`observe` and :meth:`observation` are the camera tier's words — a *view* is one camera's name, the *mount* is
    what its entry states, and an observed view is one whose frames enter the MDP — and they are derived, entry by entry,
    so nothing here is a second home for a statement: the entries are the statement and every one of these reads them.

    Attributes:
        entries: One entry per sensor, in the order the run carries them [-]: the panel order of a recording and the
            axis order of the observation group. Each entry's own fields and refusals are
            :class:`sensetwin.sensors.kinds.SensorCfg`'s.
        renderer: The backend a declared camera renders with **when its own entry names none**, one of
            :data:`sensetwin.sensors.renderers.RENDERER_TYPES`. A default rather than the run's single answer: a camera
            entry's own ``renderer`` field wins for that camera, which is the same resolution this block's lens fallback
            takes below — so one run draws one view with the tracer and another with the RTX backend, in one process,
            each view shaded by its own renderer (``docs/sensors/README.md``). What that costs is stated there: two
            backends live at once, and the appearance a camera's backend does not read is refused rather than ignored.
        projection: The projection a camera whose entry states none is drawn through, or ``None``. This is the *fallback*
            half of the lens, not an override: an entry states its whole mount, so an entry that states a projection is
            drawn through it, and one that states none is drawn through this — "these cameras are fisheyes" is therefore
            said either by stating it on each entry or by stating it here and leaving the entries' own projections out.
            A tool's run-wide flag states it on every entry rather than here, so that "instead of the one its entry
            states" is what a run gets (`tools/run_task.py`).
        fov_deg: The horizontal field of view [deg] a camera whose entry states none is drawn at, or ``None``. Solved for
            the focal length, so a lens quoted this way cannot state an angle its optics disagree with.
        pad_coupling: How a run's gel pads are coupled to the rigid solve [-], one of
            :data:`deps.newton_pad.PAD_COUPLINGS`. Read only when this block declares a pad, and the one field here that
            is *physics* rather than a sensor: a pad is a soft body, so declaring one already decides the solver, and this
            decides how the two halves of that solver meet (`docs/sim/physics.md`). **Defaults to the proxy route**, so
            a sheet that says nothing runs the coupling whose body force is the one its own solve applied; a study states
            ``"coupled"`` to put the reaction kernel back in the graph.
    """

    entries: tuple[SensorCfg, ...] = ()
    renderer: str = RENDERER_NEWTON_WARP
    projection: str | None = None
    fov_deg: float | None = None
    pad_coupling: str = PAD_COUPLING_PROXY
    modalities: tuple[str, ...] = ("rgb",)
    record_samples: bool = False
    force_observe: bool = False
    depth_profile: str = "clean"
    automatic_contacts: AutomaticContactCfg | None = None
    audio_source: AudioSourceCfg | None = None

    # ------------------------------------------------------------------ what a run carries

    def of_kind(self, kind: str) -> tuple[SensorCfg, ...]:
        """Returns the entries of one kind, in the order the run carries them [-].

        Args:
            kind: A registered kind's name, e.g. ``"camera"``.

        Returns:
            The entries whose ``kind`` is that name.
        """
        return tuple(entry for entry in self.entries if entry.kind == str(kind))

    def camera_entries(self) -> tuple[SensorCfg, ...]:
        """Returns the camera entries, in panel order [-]: :meth:`of_kind` for the camera kind."""
        return self.of_kind(CAMERA_KIND.name)

    def pad_entries(self) -> tuple[SensorCfg, ...]:
        """Returns the tactile entries, in panel order [-]: :meth:`of_kind` for the tactile kind.

        The physics half of the same block: a tactile entry is a pad, and the environment registers these with the model
        before the scene is built (:func:`tasks.cfg.SensorsCfg.pads`).
        """
        return self.of_kind(TACTILE_KIND.name)

    def pads(self) -> tuple[PadSpec, ...]:
        """Returns the gel pads this block declares [-], one per tactile entry, in panel order.

        What the environment hands to :func:`deps.newton_pad.bind_pads`, and the reason a tactile sensor is not only a
        picture: the *body* is a soft body of the run's own Newton model, so a pad has to exist as physics before a scene
        exists at all. Resolved through the tactile tier rather than here, so an entry that names no asset or no body is
        refused by the kind that knows what those fields mean.

        Raises:
            ValueError: If a tactile entry is incomplete, from :func:`sensetwin.sensors.tactile.pad_spec`.
        """
        return tuple(pad_spec(entry) for entry in self.pad_entries())

    def audio_entries(self) -> tuple[SensorCfg, ...]:
        """Returns the audio entries (`kind: audio`), in declared order."""
        return self.of_kind("audio")

    @property
    def tactile_observe(self) -> tuple[str, ...]:
        """The tactile sensors whose frames enter observations (`role: observe`)."""
        return tuple(entry.name for entry in self.pad_entries() if entry.role == ROLE_OBSERVE)

    @property
    def audio_observe(self) -> tuple[str, ...]:
        """The audio sensors whose Log-Mel observations enter the MDP (`role: observe`)."""
        return tuple(entry.name for entry in self.audio_entries() if entry.role == ROLE_OBSERVE)

    def entry(self, name: str) -> SensorCfg | None:
        """Returns the entry with this name, or ``None`` when no sensor of this run carries it.

        Args:
            name: The sensor's own name [-].
        """
        wanted = str(name)
        return next((entry for entry in self.entries if entry.name == wanted), None)

    def names(self) -> tuple[str, ...]:
        """Returns every declared sensor's name, in the order the run carries them [-].

        Used by the task config to refuse a mount stated for a camera it does not carry: a statement about a sensor that
        is never built is a setting that would never land.
        """
        return tuple(entry.name for entry in self.entries)

    @property
    def views(self) -> tuple[str, ...]:
        """The camera names this run carries, in panel order [-].

        The word the recording, the spec and every frame reader already address: the first name is the leftmost panel of
        a recording (``sensetwin.sensors.camera.camera_entity_name``).
        """
        return tuple(entry.name for entry in self.camera_entries())

    @property
    def mounts(self) -> tuple[SensorCfg, ...]:
        """The camera entries themselves, in panel order [-]: the *statement* a manifest records.

        The entries rather than resolved mounts, because what a dataset has to be able to say is what the sheet stated —
        and :meth:`resolved_mounts` is the same list turned into the tier's own value.
        """
        return self.camera_entries()

    @property
    def observe(self) -> tuple[str, ...]:
        """The cameras whose frames enter the **MDP** as an observation group, in axis order [-].

        Opt-in, because it is not free: the observation manager's terms are float32 rows, so each observed view costs
        ``height x width x 3 x 4`` bytes per environment per step and one kernel to fill it. A camera nobody models is a
        camera the run should not pay for, and a camera that is recorded is already rendered — so the marginal cost of
        observing one is the copy and not the render.
        """
        return tuple(
            entry.name for entry in self.camera_entries() if entry.role == ROLE_OBSERVE
        )

    def resolved_mounts(self) -> tuple[CameraMount, ...]:
        """Returns the mounts this block describes, resolved through the camera tier.

        Public because the scene and the environment both need them and both go through
        :func:`sensetwin.sensors.camera.camera_mounts` anyway: this is that call with this block's own fields, so a caller
        that resolves the mounts itself cannot disagree with this config's own validation about what they are — and an
        entry that leaves a field of its mount out, a lens the tier cannot draw, or a placement that describes no camera
        is refused here as well as there.
        """
        return camera_mounts(self.camera_entries(), projection=self.projection, fov_deg=self.fov_deg)

    def isp_requested(self) -> bool:
        """Return whether any declared camera enables PPISP."""
        return any(
            entry.isp is not None and entry.isp != ""
            for entry in self.camera_entries()
        )

    def hdr_views(self) -> tuple[str, ...]:
        """Return camera names whose optional HDR diagnostic is enabled."""
        return tuple(
            entry.name
            for entry in self.camera_entries()
            if bool(entry.record_hdr)
        )

    def observation(self, modality: str = "rgb") -> CameraObsCfg | None:
        """Returns the observation group this block declares, or ``None`` when it observes no camera.

        Resolves the mounts, because the group's shape is the cameras' own: the resolution of every observed view has to
        be *one* resolution (a group is one tensor, and a model's image tensor stacks its cameras), and the width is
        three channels of one frame per view. An observed name that this run does not carry is refused here, and so is a
        pair of observed cameras whose entries disagree about their resolution.

        Returns:
            The group's config, ready to be placed in an observations config, or ``None``.

        Raises:
            ValueError: If an observed camera is not one this run carries, is named twice, or the observed cameras'
                resolutions differ.
        """
        from sensetwin.envs.sensed import CAMERA_MODALITIES
        if len(set(self.modalities)) != len(self.modalities) or not self.modalities:
            raise ValueError("camera modalities must be non-empty and unique")
        unknown = set(self.modalities) - set(CAMERA_MODALITIES)
        if unknown:
            raise ValueError(f"unsupported camera modalities {sorted(unknown)}")
        if modality not in self.modalities:
            return None
        observed = self.observe
        if modality != "rgb":
            from sensetwin.sensors.vision.renderers import RENDERER_OVRTX
            for view in observed:
                backend = self.backend_of(view)
                if backend.name == RENDERER_OVRTX:
                    # OVRTX uses Newton 1.6 GPU BVH companion depth (same ray-distance convention!)
                    continue
                if "depth" not in backend.data_types:
                    raise ValueError(f"camera {view!r} cannot provide required {modality}")
                if backend.name != RENDERER_NEWTON_WARP:
                    raise ValueError(f"camera {view!r}: metric observations currently require Newton "
                                     "ray-distance depth; this backend's depth convention is not validated")
        if not observed:
            return None
        if len(set(observed)) != len(observed):
            raise ValueError(f"a camera is observed twice ({list(observed)}); a frame belongs in the group once")
        mounts = {mount.name: mount for mount in self.resolved_mounts()}
        sizes = {(mounts[name].width, mounts[name].height) for name in observed}
        if len(sizes) != 1:
            raise ValueError(
                f"the observed cameras have different resolutions ({sorted(sizes)}). One group is one tensor and a "
                f"model's image input stacks its cameras, so the observed cameras have to share a resolution — draw the "
                f"others at this one with a per-entry `width`/`height`, or observe one of them"
            )
        width, height = sizes.pop()
        from sensetwin.envs.mdp.depth import camera_geometry
        channels = CAMERA_MODALITIES[modality][1]
        geometry = {} if modality == "rgb" else {"modality": modality}
        return CameraObsCfg(
            frames=ObsTerm(
                func=camera_frames if modality == "rgb" else camera_geometry,
                params={
                    "views": observed,
                    "height": int(height),
                    "width": int(width),
                    "out_dim": len(observed) * int(height) * int(width) * channels,
                    **geometry,
                },
            )
        )

    # ------------------------------------------------------------------ the camera half's run-wide statements

    def bind_observations(self, observations) -> None:
        from sensetwin.envs.sensed import CAMERA_MODALITIES
        from sensetwin.envs.cfg_force import ForceObsCfg
        if self.force_observe and self.entry("contact") is None:
            raise ValueError("force observation requires the contact sensor")
        observations.force = ForceObsCfg() if self.force_observe else None
        for modality, (group, *_) in CAMERA_MODALITIES.items():
            setattr(observations, group, self.observation(modality))

    def renderer_backend(self) -> RendererSpec:
        """Returns the backend this block states as its default [-], refusing a name the tier does not carry.

        The block's *own* field, i.e. what a camera whose entry names none renders with — not "the run's backend", which
        is a question about one camera and is :meth:`backend_of`'s. A caller that iterates the whole run asks
        :meth:`renderer_backends` instead.
        """
        return renderer_spec(self.renderer)

    def backend_of(self, view: str) -> RendererSpec:
        """Returns the backend one camera of this run renders with [-]: its entry's own, or the block's.

        The one place a caller asks what draws a *named* camera, and therefore the reason no caller branches on a
        backend's name: the entry's ``renderer`` where it states one and :attr:`renderer` otherwise, which is how the
        block's ``projection``/``fov_deg`` already resolve against an entry's own. The spec says how a stated lens
        reaches the backend and whether an appearance applies, so the scene builder and the environment read a fact here
        rather than testing the name themselves (``docs/sensors/README.md``).

        Args:
            view: The camera's name, one of :attr:`views`.

        Returns:
            That camera's backend spec.

        Raises:
            ValueError: If no camera of this run carries the name — a backend is a statement about a camera a run has —
                or if the name an entry states is not one the tier carries, in which case the camera is named as well.
        """
        wanted = str(view)
        entry = next((found for found in self.camera_entries() if found.name == wanted), None)
        if entry is None:
            raise ValueError(
                f"no camera of this run is called {wanted!r} (its views are {list(self.views)}); a backend is a "
                f"statement about a camera the run carries"
            )
        try:
            return renderer_spec(entry.renderer or self.renderer)
        except ValueError as refused:
            raise ValueError(f"camera {wanted!r}: {refused}") from None

    def renderer_backends(self) -> tuple[RendererSpec, ...]:
        """Returns the distinct backends this run's cameras render with [-], in panel order.

        Deduplicated by name, because two views on one backend are one backend — which is the fact the RTX half of this
        tier rests on (one context, one render product per camera, ``deps/ovrtx_renderer``) — so this is what a caller
        that has to do something *per backend* iterates: the rendering paths to install, the appearance mechanisms that
        are live, the classes upstream's renderer factory hands out. Empty for a run that carries no camera.
        """
        found: dict[str, RendererSpec] = {}
        for view in self.views:
            spec = self.backend_of(view)
            found.setdefault(spec.name, spec)
        return tuple(found.values())

    def renderer_paths(self) -> tuple[str, ...]:
        """Returns the rendering paths this block's cameras need installed [-], empty for the tracer alone.

        **Every** distinct path, because a run whose cameras name different backends draws with both: ``renderer: ovrtx``
        on one entry is a task's statement and ``--renderers ovrtx`` is a machine's, while
        :attr:`sensetwin.sensors.renderers.RendererSpec.path` is what makes them the same word
        (``docs/installation.md``). A run hands this to the dependency seam so that the paths it is about to draw
        with are the paths the seam judges and repairs, and a run that renders with the Warp tracer names none — its
        runtime rides with the stack, so there is no path for a machine to choose.
        """
        return tuple(dict.fromkeys(spec.path for spec in self.renderer_backends() if spec.path))

    def views_drawing(self, appearance: str) -> tuple[str, ...]:
        """Returns the cameras whose backend reads one appearance mechanism [-], in panel order.

        The question the scene builder asks of the *set* rather than of one name: an appearance is the tracer's light
        arrays and model colour rows or the stage's own prims and materials, and a run whose cameras name different
        backends has **both** mechanisms live — each written for the cameras that read it, so no view is drawn with an
        appearance nobody wrote (``docs/sensors/README.md``). Empty for a mechanism no camera of this run reads,
        which is what leaves a single-backend run's scene exactly what it was.

        Args:
            appearance: One of :data:`sensetwin.sensors.renderers.APPEARANCE_TRACER`,
                :data:`~sensetwin.sensors.renderers.APPEARANCE_STAGE` or ``""``.
        """
        return tuple(view for view in self.views if self.backend_of(view).draws_appearance == str(appearance))

    def views_without_appearance(self) -> tuple[str, ...]:
        """Returns the cameras whose backend draws no appearance this tier writes [-], in panel order.

        The other half of the pair, and the one a stated rig, paint or sky is refused against: a backend whose spec
        names :data:`~sensetwin.sensors.renderers.APPEARANCE_NONE` shades from the USD's own materials and lights without
        this tier authoring any of them, so an appearance beside it is a statement that would never land. **Per view**
        rather than per run, because the cameras need not agree: the same block may draw one view through the tracer,
        where the rig and the paint are written, and another through a backend that reads neither.
        """
        return tuple(view for view in self.views if not self.backend_of(view).draws_appearance)

    def unsupported_by_renderer(self) -> list[str]:
        """Returns the lens statements some camera's backend cannot honour, each naming the camera [-].

        Not a validation of the *fields* — each is legal on its own — but of the pair: a lens reaches a backend by one of
        the routes its spec names, and a backend whose route is :data:`~sensetwin.sensors.renderers.LENS_NONE` reads the
        camera prim, which can state a focal length over an aperture and nothing else. So what such a backend cannot
        honour is a lens that is not a centred ideal pinhole: the run-wide re-lens for a camera whose entry leaves those
        fields out, and any entry whose own lens is a projection the prim has no schema for, a distortion, or an angular
        limit. A camera whose entry states an ideal pinhole is *not* reported, which is what keeps a prim-reading backend
        usable at all (``docs/sensors/README.md``). **Per camera**, because the backends need not agree: one view may be a
        fisheye tracer frame while another is refused for the same statement.
        Returned rather than raised so the task config can say what else it knows in one message instead of this method
        inventing a second voice.
        """
        stated: list[str] = []
        for entry in self.camera_entries():
            backend = self.backend_of(entry.name)
            if backend.lens:
                continue
            unhonoured: list[str] = []
            if entry.projection is None and self.projection is not None:
                unhonoured.append(f"projection={self.projection!r}")
            if entry.fov_deg is None and self.fov_deg is not None:
                unhonoured.append(f"fov_deg={self.fov_deg}")
            if not _ideal_pinhole(entry):
                unhonoured.append(f"the lens {entry.name!r} states")
            if unhonoured:
                stated.append(
                    f"camera {entry.name!r} renders with {backend.name!r} ({backend.why}) and states "
                    f"{', '.join(unhonoured)}"
                )
        return stated

    # ------------------------------------------------------------------ what a caller states

    def state_lens(
        self, name: str, *, projection: str | None = None, fov_deg: float | None = None
    ) -> SensorCfg:
        """States one camera's lens, in place, and returns the entry it landed in.

        For a caller that *writes* a per-camera statement rather than reading one — the camera lens flags
        (``tools/run_task.py``), whose ``VIEW=`` form is an entry's own field stated from a command line. An entry is
        frozen, so this is where one is replaced rather than set.

        Args:
            name: The camera the statement is about. It must be one this run carries; the caller checks that, because
                only it knows whether the name came from a flag or from the sheet.
            projection: The projection to state, or ``None`` to leave that field alone.
            fov_deg: The horizontal field of view to state [deg], or ``None`` to leave that field alone.

        Returns:
            The entry that now states it.

        Raises:
            ValueError: If no sensor of this run carries that name.
        """
        wanted = str(name)
        current = self.entry(wanted)
        if current is None:
            raise ValueError(
                f"no sensor of this run is called {wanted!r} (its sensors are {list(self.names())}); a lens is stated "
                f"for a camera the task declares"
            )
        changes = {
            field: value
            for field, value in (("projection", projection), ("fov_deg", fov_deg))
            if value is not None
        }
        updated = replace(current, **changes)
        self.entries = tuple(updated if entry is current else entry for entry in self.entries)
        return updated

    def state_observe(self, names: Sequence[str]) -> None:
        """States which cameras' frames enter the MDP, in place: the ones a run asked to observe.

        What ``--camera-observe`` means to a task config, and the mirror of :meth:`state_lens`. :attr:`observe` is
        *derived* from the entries' roles, so a caller that states an observation set is re-roling the camera entries —
        the named ones to :data:`~sensetwin.sensors.kinds.ROLE_OBSERVE` and every other camera to
        :data:`~sensetwin.sensors.kinds.ROLE_RECORD` — while the entries of a kind that offers no role are left exactly as
        they are, because a contact sensor is not an observation a study may decline.

        **The axis order is the entries' order**, which is also the panel order: one list holds both, so a caller that
        wants a different axis order states the entries in that order (`docs/envs/README.md`).

        Args:
            names: The cameras whose frames enter the MDP. A name this run does not carry is refused rather than
                ignored — a camera that is never built has no frame to observe.

        Raises:
            ValueError: If a name is not one of this run's cameras.
        """
        wanted = {str(name) for name in names}
        unknown = sorted(wanted - set(self.views))
        if unknown:
            raise ValueError(
                f"names {unknown}, which this run does not carry (its cameras are {list(self.views) or 'none'}); a "
                f"camera that is never built has no frame to observe"
            )
        self.entries = tuple(
            replace(entry, role=ROLE_OBSERVE if entry.name in wanted else ROLE_RECORD)
            if entry.kind == CAMERA_KIND.name
            else entry
            for entry in self.entries
        )

    def select(self, roles: Sequence[Any]) -> None:
        """Keeps, orders and re-roles the entries a study's role file names, in place.

        What a role file means to a task config, and the one implementation of it
        (:meth:`sensetwin.sensors.views.ViewsConfigFile.apply`). The sensors whose kind offers roles are kept in the
        file's order with the role it states; a sensor whose kind offers none is left exactly as the task declared it,
        because the file has no statement to make about one — it is built, and it is first in the list so that the
        *camera* order, which is panel order, is the study's own.

        Args:
            roles: The role file's entries, each naming a sensor and the role it plays; see
                :class:`sensetwin.sensors.views.ViewRoleCfg`.

        Raises:
            ValueError: If an entry is refused by :class:`sensetwin.sensors.kinds.SensorCfg` — a role the kind does not
                offer is the one that can happen here, and it is refused with the kind's own roles named.
        """
        chosen: list[SensorCfg] = []
        for role in roles:
            current = self.entry(str(role.name))
            if current is None:
                raise ValueError(
                    f"the role file names {role.name!r}, which this run does not carry (its sensors are "
                    f"{list(self.names())})"
                )
            chosen.append(replace(current, role=str(role.role)))
        fixed = [entry for entry in self.entries if not entry.kind_row().roles]
        self.entries = (*fixed, *chosen)

    def drop_kind(self, kind: str) -> None:
        """Drops every sensor of one kind, in place, and leaves the rest exactly as they are.

        What ``--no-camera`` means to a task config: the camera entries go, so no camera sensor is constructed and no
        camera observation group is declared (the group is derived from the entries whose role is ``observe``), while the
        sensors another kind declares — the contact sensors, which have no role to drop — stay as the sheet stated them.
        """
        wanted = str(kind)
        self.entries = tuple(entry for entry in self.entries if entry.kind != wanted)


def _ideal_pinhole(entry: SensorCfg) -> bool:
    """Whether one camera entry's lens is the one a camera prim can state exactly [-].

    A prim states a focal length over an aperture and nothing else, so the lenses it *is* are the centred ideal
    pinholes: a projection the prim has no schema for, a Brown-Conrady or Kannala-Brandt distortion, and an angular
    limit are each a statement a prim cannot carry (`docs/sensors/README.md`). Asked of an *entry* rather than of a
    resolved mount because the run-wide statement is not part of it — an entry that states an ideal pinhole is one a
    prim-reading backend can be given whatever the run says about every camera at once.
    """
    return (
        (entry.projection or MODE_PERSPECTIVE) == MODE_PERSPECTIVE
        and not entry.radial
        and not entry.tangential
        and not entry.polynomial
        and entry.angular_limit_deg is None
    )
