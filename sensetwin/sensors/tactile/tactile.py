"""A tactile sensor as a task declares it: a gel pad on a body, its grid, and the read that hands one out.

The third subject of this tier (§14), and the one that makes the other two reachable from a config file. A **pad** is an
asset and a soft body (``sensetwin.sensors.pad``, ``sensetwin.sensors.gel``), a **frame** is a ray cast and a network
(``sensetwin.sensors.vbts``), and what was missing between them and a run is this: the entry a sheet declares, the sensor
entity it becomes, and the one read that turns the model's particle buffer into a picture.

**The sensor is on the body, and that is where its prim is.** A pad has no prim of its own — it is not a USD shape of the
scene, it is particles a callback added to the built model (``deps.newton_pad``) — so the entity's ``prim_path`` is the
**body the pad is glued to, at any depth below the robot**, which is what makes the sensor's environment count and its
per-environment read the framework's own rather than a count this module invents. The pad's placement in that body is the
entry's ``pos``/``rot``, in the body's frame, exactly as :class:`sensetwin.sensors.gel.PadSpec` states it.

**The read is lazy and it is what draws**, on the camera's own pattern (``docs/sensors/tactile/README.md``): a sensor's ``data`` is
filled when something asks for it, and nothing here renders on a schedule. What is *not* lazy is the **glue** — the gel is
carried by the frame it is glued to and its mounting face is pinned to it by the physics step itself
(``deps.newton_pad.follow_pads``), because a gel's shape must not depend on whether anything read it.

**And a lazy read states no cadence**, because a cadence is a clock that can miss it: the sensor is built at
:data:`PAD_UPDATE_PERIOD` rather than at the run's ``update_period``, and that constant is where the measurement behind
the change lives.

**The grid is the sensor's, not the asset's** (``docs/sensors/tactile/README.md``): ``width``/``height``/``pixel_size`` and the
two depth numbers are fields of the entry, falling back on :class:`~sensetwin.sensors.pad.PadGrid`'s own the way a lens
field falls back on the run-wide statement. So the same pad photographed at 400 x 400 and at 32 x 32 is two sensors, and
which one a run carries is a line in its sheet.

**And what those rays are cast at is a second word of the entry's own** (``cast_at``, §14.9): the pad's **coat**, which
is the tier's own and what every number in §14 was measured with, or the model's **shapes** — the object a camera
standing inside the gel would see past its own elastomer. The grid, the lens, the network and the picture are one
sensor's either way; what changes is the surface the plane and the colour frame are made of, and with it the
*resolution*, because the coat is an asset with 43 cast vertices across a 400 px picture while a shape is at the
object's own mesh. So the same pad at two casts is two sensors, on the same footing as two grids.

**One read yields one frame.** :meth:`TactileSensor.read` captures a pad state once and returns a ``TactileFrame`` with
the final RGB image plus simulation-only diagnostics from that same capture. RGB, depth, marker and metric accessors
reuse the cached read within a physics step, so a recording does not repeat the optical model or combine values from
different snapshots. Real hardware uses the same ``TactileFrame`` image contract but has no diagnostic layers.

**The tier is one subject per file.** :mod:`sensetwin.sensors.tactile_constants` holds the numbers it states about
itself, :mod:`sensetwin.sensors.tactile_config` what one entry resolves to and the config it becomes, and
:mod:`sensetwin.sensors.tactile_reads` the reads a study takes of a pad — and this module re-exports all three, so
every name a caller imported from ``sensetwin.sensors.tactile`` is still importable from it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sensetwin.sim.backends import SensorBaseCfg, configclass, resolve_symbol
from sensetwin.math.rotation import quat_to_matrix
from sensetwin.sensors.tactile.gel import PAD_ATTACHMENTS, GelMaterial, GelPad, PadSpec
from sensetwin.sensors.kinds import ROLE_OBSERVE, ROLE_RECORD, TACTILE_FIELDS, SensorCfg, SensorKind
from sensetwin.sensors.tactile.pad import PadGrid, PadRig, read_pad
from sensetwin.sensors.tactile.tactile_frame import (
    SimTactileRead,
    TactileDiagnostics,
    TactileFrame,
)
from sensetwin.sensors.tactile.vbts import PadState, VbtsRenderer, load_mlp, read_reference
from sensetwin.sensors.tactile.vbts_scene import ShapesSight

__all__ = [
    "PAD_UPDATE_PERIOD",
    "TACTILE_ENTITY_PREFIX",
    "TACTILE_FIELDS",
    "TACTILE_KIND",
    "TACTILE_RENDERER_VBTS",
    "TACTILE_RENDERERS",
    "SimTactileRead",
    "TactileDiagnostics",
    "TactileFrame",
    "TactileKind",
    "TactileSensor",
    "TactileSensorCfg",
    "TactileSensorData",
    "pad_colour",
    "pad_depth",
    "pad_flow",
    "pad_grid",
    "pad_marker_dots",
    "pad_markers",
    "pad_paint",
    "pad_picture",
    "pad_press",
    "pad_rgb",
    "pad_spec",
    "tactile_cast",
    "tactile_entity_name",
    "tactile_renderer",
]

from sensetwin.sensors.tactile.tactile_constants import PAD_CAST_SHAPES, PAD_PICTURE_SCALE_M, PAD_UPDATE_PERIOD, TACTILE_ENTITY_PREFIX, TACTILE_RENDERER_VBTS, TACTILE_RENDERERS

from sensetwin.sensors.tactile.tactile_config import TactileSensorCfg, TactileSensorData, pad_grid, pad_spec, tactile_cast, tactile_entity_name, tactile_renderer

from sensetwin.sensors.tactile.tactile_reads import pad_colour, pad_depth, pad_flow, pad_marker_dots, pad_markers, pad_paint, pad_picture, pad_press, pad_rgb


class TactileSensor(resolve_symbol("SensorBase")[0]):
    """One pad of the model, as a sensor: the read that hands out its vertices and its pose.

    Built by the scene from a :class:`TactileSensorCfg`, and bound to the pad the model actually carries — the registry
    :mod:`deps.newton_pad` fills when it adds the bodies. The binding is by **name** and it is checked: a sensor whose pad
    never reached the model is a sensor that would answer with nothing, and it raises here rather than at the first read.
    """

    cfg: TactileSensorCfg

    def __init__(self, cfg: TactileSensorCfg):
        """Initializes the sensor, with no pad bound yet.

        Args:
            cfg: The sensor's configuration.
        """
        self._data = TactileSensorData()
        self._pads: tuple[GelPad, ...] = ()
        self._rig: PadRig | None = None
        self._index: torch.Tensor | None = None
        self._rest: torch.Tensor | None = None
        """``(n_vertices, 3)`` the pad at rest **in its own frame** [m], cached when it binds; see :meth:`press`."""
        self._stick: torch.Tensor | None = None
        """``(n_vertices,)`` bool of the glued vertices [-], cached when the pad binds; see :meth:`press`."""
        self._coat: torch.Tensor | None = None
        """``(n_vertices,)`` bool of the coated vertices [-], cached when the pad binds; see :meth:`press`."""
        self._placement_rotation: torch.Tensor | None = None
        """``(3, 3)`` the pad's placement in the body's frame [-], cached when the pad binds; see :meth:`press`."""
        self._placement_position: torch.Tensor | None = None
        """``(3,)`` the pad's origin in the body's frame [m], cached when the pad binds; see :meth:`press`."""
        self._renderer: VbtsRenderer | None = None
        self._taxim: Any | None = None
        self._taxim_checked: bool = False
        self._taxim_cache_step: dict[int, int] = {}
        self._taxim_cache: dict[
            int, tuple[np.ndarray, np.ndarray | None, np.ndarray]
        ] = {}
        self._taxim_cache_deformed: dict[int, bool] = {}
        self._read_cache_step: dict[int, int] = {}
        self._read_cache: dict[int, SimTactileRead] = {}
        self._external_force_n: np.ndarray | None = None
        super().__init__(cfg)

    def __str__(self) -> str:
        """Returns a one-line description [-], which is what a scene log prints."""
        return (
            f"tactile sensor '{self.cfg.name}' on {self.cfg.bind}: pad {self.cfg.pad}, "
            f"{self.cfg.grid().width}x{self.cfg.grid().height}, {self.cfg.renderer}, {self.num_instances} instance(s)"
        )

    @property
    def num_instances(self) -> int:
        """Environments this sensor reads [-]: one instance per pad of the model, one pad per world."""
        return self._num_envs

    def renderer(self) -> VbtsRenderer:
        """Returns this pad's renderer, built on the first read.

        Lazy for the reason the read is: a run that records a pad's *geometry* and never draws it — which is the state
        this tier is in for a study — pays for a ray cast only when something asks for a picture. The network and the
        reference photograph are read here too, which is what makes them a file a run states rather than an import.

        **And so is the sight, when the entry casts at the model's shapes.** It is built from the *built model* and not
        from the asset, which is why it is made here rather than in the config: a model exists only inside a run, and a
        renderer for a pad whose rays are cast at the scene is a renderer that needs one.
        """
        if self._renderer is None:
            if self._rig is None:
                raise RuntimeError(f"tactile sensor {self.cfg.name!r} has no pad; it has not initialized")
            mlp = load_mlp(self.cfg.mlp, device=str(self._device)) if self.cfg.mlp else None
            reference = (
                read_reference(self.cfg.reference, height=self.cfg.grid().height, width=self.cfg.grid().width)
                if self.cfg.reference
                else None
            )
            if (mlp is None) != (reference is None):
                raise ValueError(
                    f"tactile sensor {self.cfg.name!r} states "
                    f"{'a network without the picture it is a residual against' if mlp else 'a reference picture without a network'}"
                    f"; the two are one statement (`sensetwin.sensors.vbts`)"
                )
            sight = None
            if str(getattr(self.cfg, "cast_at", "") or "") == PAD_CAST_SHAPES:
                sight = ShapesSight.of_scene(device=str(self._device))
            self._renderer = VbtsRenderer(
                self._rig, mlp=mlp, reference=reference, sight=sight, device=str(self._device)
            )
        return self._renderer

    def read(
        self,
        env: int = 0,
        *,
        return_deformed: bool = True,
    ) -> SimTactileRead:
        """Returns one image and its diagnostics from one captured pad state."""
        environment = int(env)
        step = self._current_step_key()
        cached = self._cached_read(environment, step)
        if cached is not None:
            return cached
        read = self._read_current(environment, return_deformed)
        if step >= 0:
            self._read_cache_step[environment] = step
            self._read_cache[environment] = read
        return read

    def _cached_read(self, env: int, step: int) -> SimTactileRead | None:
        if step < 0:
            return None
        if self._read_cache_step.get(env) != step:
            return None
        return self._read_cache[env]

    def _read_current(
        self,
        env: int,
        return_deformed: bool,
    ) -> SimTactileRead:
        backend = str(
            getattr(self.cfg, "optical_backend", "") or ""
        ).strip().lower()
        if backend != "taxim":
            return self._latent_read(env)
        rgb, depth_m, marker_flow_mm = self._taxim_render_env(
            env, return_deformed=return_deformed
        )
        return self._simulation_read(
            env, rgb, depth_m, marker_flow_mm,
            native_depth_m=depth_m, native_rgb=rgb,
        )

    def _latent_read(self, env: int) -> SimTactileRead:
        state, pad = self.pad_state(env)
        renderer = self.renderer()
        depth_m = np.asarray(
            renderer.depth(state, world=int(env)),
            dtype=np.float32,
        )
        marker_flow_mm = self._fem_marker_flow_mm(state, pad)
        if self.cfg.mlp and self.cfg.reference:
            rgb = np.asarray(
                renderer.render(state, world=int(env)),
                dtype=np.uint8,
            )
        else:
            marker_pixels = self.cfg.grid().pixel_of(renderer.markers(state))
            rgb = pad_paint(
                depth_m,
                PAD_PICTURE_SCALE_M,
                marker_pixels,
            )
        return self._simulation_read(
            env,
            rgb,
            depth_m,
            marker_flow_mm,
            native_depth_m=depth_m,
            native_rgb=rgb,
        )

    def _simulation_read(
        self,
        env: int,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        marker_flow_mm: np.ndarray,
        *,
        native_depth_m: np.ndarray,
        native_rgb: np.ndarray,
    ) -> SimTactileRead:
        return SimTactileRead(
            frame=TactileFrame(rgb=np.asarray(rgb, dtype=np.uint8)),
            diagnostics=TactileDiagnostics(
                depth_m=np.asarray(depth_m, dtype=np.float32),
                marker_flow_mm=np.asarray(marker_flow_mm, dtype=np.float32),
                metrics=self._metrics_from_arrays(env, depth_m, marker_flow_mm),
                native_depth_m=np.asarray(native_depth_m, dtype=np.float32),
                native_rgb=np.asarray(native_rgb, dtype=np.uint8),
            ),
        )

    def _metrics_from_arrays(
        self,
        env: int,
        depth_m: np.ndarray,
        marker_flow_mm: np.ndarray,
    ) -> dict[str, float]:
        depth_mm = np.asarray(depth_m, dtype=np.float64) * 1000.0
        pixel_mm = float(self.cfg.grid().pixel_size) * 1000.0
        contact_area_mm2 = (
            float((depth_mm > 0.03).sum()) * pixel_mm * pixel_mm
        )
        flow_magnitude = np.linalg.norm(marker_flow_mm, axis=-1)
        press_mm = float(
            self.press()[int(env)].detach().cpu().item()
        ) * 1000.0
        force_n = (
            float(self._external_force_n[int(env)])
            if self._external_force_n is not None
            and int(env) < len(self._external_force_n)
            else 0.0
        )
        return {
            "peak_mm": float(depth_mm.max()),
            "press_mm": press_mm,
            "area_mm2": contact_area_mm2,
            "force_n": force_n,
            "max_flow_mm": (
                float(flow_magnitude.max())
                if flow_magnitude.size
                else 0.0
            ),
            "mean_flow_mm": (
                float(flow_magnitude.mean())
                if flow_magnitude.size
                else 0.0
            ),
        }

    def depth(self, env: int = 0) -> np.ndarray:
        """Returns one environment's **depth plane** [m], ``(height, width)`` float32.

        The sensor's own output and the number a study reads: the cast is the part that has to be right before anything is
        painted, and Taccel returns it beside the colour frame (`docs/sensors/tactile/README.md`). What the plane *is* is the
        entry's ``cast_at``: the gel's deformation where the rays are cast at the coat, and the object's own intrusion
        where they are cast at the model's shapes (§14.9).
        """
        return self.read(env).diagnostics.depth_m.copy()

    def press(self) -> torch.Tensor:
        """Returns the deepest indentation each environment's pad is carrying [m], ``(num_instances,)``.

        The read :func:`pad_press` hands out, and the only one here that never becomes a host array or a picture: a
        controller deciding on a grip asks once per control step, so this is a gather of the pad's own vertices out of
        the particle buffer, the rotation into the frame the pad is stated in, and a maximum — no cast, no pixel grid and
        nothing the grid's resolution could change.

        **The frame is composed here rather than read**: :attr:`TactileSensorData.pad_frame` holds the pose of the *body*
        the pad is glued to — it is what a ray is cast from, and the renderer composes the placement onto it on the host
        (:meth:`sensetwin.sensors.gel.GelPad.world_frame`). Doing that per control step would be a device-to-host round
        trip per environment, so the placement is cached as a rotation and an offset and the composition is the two
        lines below — the same statement, in the language the particles are already in.

        See :meth:`sensetwin.sensors.pad.PadRig.rest_vertices` for what "indentation" is measured against, and
        :func:`pad_press` for the transport the glued vertices take off.
        """
        assert self._rest is not None and self._stick is not None and self._coat is not None, (
            "the rest shape and the two masks are cached when the pad binds, which `_initialize_impl` is"
        )
        body = self.data.pad_frame
        points = self.data.coat_points
        assert body is not None and points is not None, "a read fills both buffers before it returns"
        body_rotation = quat_to_matrix(body[:, 3:])
        rotation = body_rotation
        position = body[:, :3]
        if self._placement_rotation is not None and self._placement_position is not None:
            rotation = body_rotation @ self._placement_rotation
            position = position + torch.einsum("nij,j->ni", body_rotation, self._placement_position)
        local = torch.einsum("nji,nvj->nvi", rotation, points - position[:, None, :])
        moved = local - self._rest
        transport = moved[:, self._stick].mean(dim=1)
        return (moved[:, self._coat] - transport[:, None])[..., 2].amax(dim=-1)

    def _current_step_key(self) -> int:
        try:
            NewtonManager = resolve_symbol("NewtonManager")[0]
            if hasattr(NewtonManager, "get_physics_step_count"):
                return int(NewtonManager.get_physics_step_count())
            sim = getattr(NewtonManager, "_sim", None)
            if sim is not None and hasattr(sim, "get_physics_step_count"):
                return int(sim.get_physics_step_count())
        except Exception:
            pass
        return -1

    def _ensure_taxim(self) -> Any | None:
        if self._taxim_checked:
            return self._taxim
        self._taxim_checked = True
        if str(getattr(self.cfg, "optical_backend", "") or "").strip().lower() != "taxim":
            return None
        from sensetwin.sensors.tactile.taxim_optical import default_gelsight_calib_dir, default_xense_calib_dir, get_cached_taxim_model

        pad_lower = str(self.cfg.pad or "").lower()
        serial = str(getattr(self.cfg, "xense_serial", "") or "").strip()
        is_xense = ("xense" in pad_lower) or bool(serial)
        cdir = default_xense_calib_dir(serial) if is_xense else default_gelsight_calib_dir()
        bind_lower = str(getattr(self.cfg, "bind", "") or "").lower()
        is_right = "right" in bind_lower
        bg_over = ""
        use_clean = bool(getattr(self.cfg, "use_clean_bg", False))
        if not is_xense:
            if is_right and (cdir / "0_clean_right.png").is_file():
                bg_over = str(cdir / "0_clean_right.png")
            elif (cdir / "0_clean.png").is_file():
                use_clean = True
        self._taxim = get_cached_taxim_model(
            calib_dir=str(cdir),
            bg_override_path=bg_over,
            use_clean_bg=use_clean,
            device=str(self._device),
        )
        return self._taxim

    def _fem_marker_flow_mm(self, state: PadState, pad: GelPad, grid_rc: tuple[int, int] | None = None) -> np.ndarray:
        """Compute true 3D Newton VBD FEM marker displacement [mm] with sub-step rigid transport subtracted."""
        renderer = self.renderer()
        grid = self.cfg.grid()
        frame = np.asarray(state.pad_frame, dtype=np.float64)
        rest = np.asarray(pad.rig.rest_vertices(), dtype=np.float64)
        moved = (np.asarray(state.vertices, dtype=np.float64) - frame[:3, 3]) @ frame[:3, :3]
        transported = moved[pad.rig.fabrication.stick].mean(axis=0) - rest[pad.rig.fabrication.stick].mean(axis=0)
        deformed_pts = renderer.markers(state)
        rest_pts = renderer.markers(PadState.at_rest(pad.rig, frame))
        rest_px = grid.pixel_of(rest_pts)
        undeformed_pts = rest_pts + transported
        flow_px = grid.pixel_of(deformed_pts) - grid.pixel_of(undeformed_pts)
        flow_mm_flat = (flow_px * (float(grid.pixel_size) * 1000.0)).astype(np.float32)
        n_m = int(flow_mm_flat.shape[0])
        # Geometrically sort markers into canonical image row-major order (row_y asc, col_x asc) so both
        # row-major rectangular assets (XenseWS 20x11, GelSight Mini 7x9) and column-major square Taccel
        # assets map every physical FEM marker to its exact (row, col) pixel slot without scrambling!
        rows_g = cols_g = 0
        if grid_rc is not None and int(grid_rc[0]) * int(grid_rc[1]) == n_m:
            rows_g, cols_g = int(grid_rc[0]), int(grid_rc[1])
        elif n_m == 220:
            rows_g, cols_g = 20, 11
        elif n_m == 63:
            rows_g, cols_g = 7, 9
        else:
            side = int(round(n_m ** 0.5))
            if side * side == n_m and side > 0:
                rows_g = cols_g = side
        if rows_g > 0 and cols_g > 0:
            # Cluster into `rows_g` rows by y, then sort each row left-to-right by x
            order_y = np.argsort(rest_px[:, 1], kind="mergesort")
            sorted_idx = np.empty(n_m, dtype=np.int64)
            for r_i in range(rows_g):
                row_slice = order_y[r_i * cols_g : (r_i + 1) * cols_g]
                sorted_idx[r_i * cols_g : (r_i + 1) * cols_g] = row_slice[np.argsort(rest_px[row_slice, 0], kind="mergesort")]
            return np.ascontiguousarray(flow_mm_flat[sorted_idx].reshape(rows_g, cols_g, 2))
        return flow_mm_flat.reshape(1, n_m, 2)

    def _taxim_render_env(
        self,
        env: int,
        *,
        return_deformed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Return cached `(rgb_u8 (H,W,3), depth_m (H,W), flow_mm (R,C,2))` for one environment."""
        return self._taxim_render_envs(
            (int(env),), return_deformed=return_deformed
        )[0]

    def _taxim_render_envs(
        self,
        env_ids: Any,
        *,
        return_deformed: bool = True,
    ) -> tuple[tuple[np.ndarray, np.ndarray | None, np.ndarray], ...]:
        """Renders uncached Taxim environments in marker-compatible batches."""
        from sensetwin.sensors.tactile.taxim_batch import uncached_envs

        ids = tuple(dict.fromkeys(int(env) for env in env_ids))
        step_key = self._current_step_key()
        missing = uncached_envs(
            ids,
            step_key,
            self._taxim_cache_step,
            self._taxim_cache,
            getattr(self, "_taxim_cache_deformed", {}),
            return_deformed,
        )
        rendered = {}
        if missing:
            rendered = self._render_missing_taxim(
                missing, step_key, return_deformed
            )
        return tuple(
            rendered.get(env, self._taxim_cache.get(env))
            for env in ids
        )

    def _render_missing_taxim(
        self,
        env_ids: Sequence[int],
        step_key: int,
        return_deformed: bool,
    ) -> dict[int, tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
        """Builds inputs, renders compatible groups, and updates caches."""
        from sensetwin.sensors.tactile.taxim_batch import render_batches

        taxim = self._ensure_taxim()
        depths, flows, grid_rc = self._taxim_inputs(taxim, env_ids)
        rgb_batch, flow_batch = render_batches(
            taxim,
            depths,
            flows,
            pre_deformed=(
                str(getattr(self.cfg, "cast_at", "") or "")
                != PAD_CAST_SHAPES
            ),
            return_deformed=return_deformed,
        )
        return self._cache_rendered(
            env_ids, depths, rgb_batch, flow_batch,
            step_key, return_deformed,
        )

    def _taxim_inputs(self, taxim, env_ids):
        grid_rc = None if taxim is None else taxim.default_marker_grid
        depths = []
        flows = []
        for env in env_ids:
            state, pad = self.pad_state(env)
            depths.append(np.asarray(
                self.renderer().depth(state, world=env),
                dtype=np.float32,
            ))
            flows.append(self._fem_marker_flow_mm(
                state, pad, grid_rc=grid_rc,
            ))
        return depths, flows, grid_rc

    def _cache_rendered(
        self,
        env_ids,
        depths,
        rgb_batch,
        flow_batch,
        step_key,
        return_deformed,
    ):
        rendered = {}
        for env, depth, rgb, flow in zip(
            env_ids,
            depths,
            rgb_batch,
            flow_batch,
            strict=True,
        ):
            result = (rgb, depth, flow)
            rendered[env] = result
            if step_key >= 0:
                self._taxim_cache_step[env] = step_key
                self._taxim_cache[env] = result
                self._taxim_cache_deformed[env] = return_deformed
        return rendered

    def frames(self) -> np.ndarray:
        """Returns all environments' pad pictures in one batch."""
        environments = range(self.num_instances)
        if (
            str(
                getattr(self.cfg, "optical_backend", "")
                or ""
            )
            .strip()
            .lower()
            == "taxim"
        ):
            rendered = self._taxim_render_envs(environments)
            return np.stack([result[0] for result in rendered], axis=0)
        return np.stack(
            [self.read(env).frame.rgb for env in environments],
            axis=0,
        )

    def reset(self, env_ids: Any | None = None) -> None:
        super().reset(env_ids)
        self._clear_read_caches(self._cache_ids(env_ids))

    def _clear_read_caches(self, ids) -> None:
        if ids is None:
            self._taxim_cache_step.clear()
            self._taxim_cache.clear()
            self._taxim_cache_deformed.clear()
            self._read_cache_step.clear()
            self._read_cache.clear()
        else:
            for e in ids:
                self._taxim_cache_step.pop(int(e), None)
                self._taxim_cache.pop(int(e), None)
                self._taxim_cache_deformed.pop(int(e), None)
                self._read_cache_step.pop(int(e), None)
                self._read_cache.pop(int(e), None)

    def _cache_ids(self, env_ids):
        if env_ids is None:
            return None
        if hasattr(env_ids, "tolist"):
            return env_ids.tolist()
        return list(env_ids)

    def contact_force_w(self) -> np.ndarray:
        """Return exact per-environment 3D world contact force `(num_envs, 3)` [N] on this VBD soft pad.

        Zero on the coupler's routes: the proxy and ADMM solves resolve the contact inside the soft solve, and neither
        publishes a per-particle force array yet (the old hand-rolled route did, through its reaction kernel). A
        controller that needs the signal for a padded run reads the rigid contact sensor instead, which is the same
        wrench the coupler applied to the object.
        """
        out = np.zeros((self._num_envs, 3), dtype=np.float32)
        if self._index is None or not self._pads:
            return out
        try:
            import warp as wp

            NewtonManager = resolve_symbol("NewtonManager")[0]
            soft_pf = getattr(NewtonManager, "_soft_particle_f", None)
            if soft_pf is None or int(soft_pf.shape[0]) == 0:
                return out
            pf = wp.to_torch(soft_pf)
            idx = self._index.to(pf.device).reshape(-1)
            gathered = torch.index_select(pf, 0, idx).view(self._num_envs, self._pads[0].count, 3)
            return gathered.sum(dim=1).detach().cpu().numpy().astype(np.float32)
        except Exception:
            return out

    def set_contact_force(self, force_n: Any) -> None:
        """Store per-env external contact force telemetry [N] (VBD physics deforms directly from contact)."""
        arr = np.asarray(force_n, dtype=np.float32).reshape(-1)
        if arr.size == 1 and self._num_envs > 1:
            arr = np.repeat(arr, self._num_envs)
        self._external_force_n = arr[: self._num_envs].copy()

    def depth_mm(self, env: int = 0) -> np.ndarray:
        """Returns one environment's depth plane [mm], ``(height, width)`` float32."""
        return (self.depth(env) * 1000.0).astype(np.float32)

    def markers(self, env: int = 0) -> np.ndarray:
        """Returns one environment's true 3D VBD FEM marker flow [mm], ``(rows, cols, 2)`` float32."""
        return self.read(env).diagnostics.marker_flow_mm.copy()

    def rgb(self, env: int = 0) -> np.ndarray:
        """Returns one environment's colour frame [-], ``(height, width, 3)`` uint8."""
        return self.read(env).frame.rgb.copy()

    def rgb_batch(self) -> np.ndarray:
        if self._uses_taxim_batch():
            rendered = self._taxim_render_envs(range(self.num_instances))
            return np.stack([result[0] for result in rendered], axis=0)
        return np.stack([self.rgb(e) for e in range(int(self.num_instances))], axis=0)

    def depth_batch(self) -> np.ndarray:
        if self._uses_taxim_batch():
            rendered = self._taxim_render_envs(range(self.num_instances))
            return np.stack([result[1] for result in rendered], axis=0)
        return np.stack([self.depth(e) for e in range(int(self.num_instances))], axis=0)

    def _uses_taxim_batch(self) -> bool:
        """Batch only real multi-environment Taxim reads."""
        backend = str(
            getattr(self.cfg, "optical_backend", "") or ""
        ).strip().lower()
        return backend == "taxim" and self.num_instances > 1

    def frames_rgb(self) -> np.ndarray:
        return self.rgb_batch()

    def frames_depth(self) -> np.ndarray:
        return self.depth_batch()

    def pose_w(self) -> np.ndarray:
        """Returns each environment's pad world pose ``(num_instances, 7)`` float32 ``[px, py, pz, qx, qy, qz, qw]``."""
        from sensetwin.sensors.tactile.pad_pose import matrix_pose

        self._update_outdated_buffers()
        frames = []
        for env, pad in enumerate(self._pads):
            matrix = pad.world_frame(self._pose_values(env))
            frames.append(matrix_pose(matrix))
        return np.stack(frames).astype(np.float32)

    def metrics(self, env: int = 0) -> dict[str, float]:
        return dict(self.read(env).diagnostics.metrics)

    def stats(self, env: int = 0) -> dict[str, float]:
        return self.metrics(env)

    @property
    def data(self) -> TactileSensorData:
        """The pad's geometry, filled by a read rather than by a schedule (see :data:`PAD_UPDATE_PERIOD`)."""
        self._update_outdated_buffers()
        return self._data

    def pad_rig(self) -> PadRig:
        """Returns the asset this sensor's pad is.

        Raises:
            RuntimeError: If the sensor has not initialized, so there is no pad to ask.
        """
        if not self._pads:
            raise RuntimeError(f"tactile sensor {self.cfg.name!r} has no pad; it has not initialized")
        return self._rig

    def pad_state(self, env: int = 0) -> Any:
        """Returns one environment's pad as the value a renderer is handed.

        The read protocol's second half, on the camera's own pattern: :func:`frame_buffer` and this are the two places a
        frame is produced, and neither renders on a schedule.

        Args:
            env: The environment's index [-].

        Returns:
            ``(PadState, GelPad)``: the pad's geometry and pose in the world, and the pad it was read from — which is
            what a renderer built once per pad is keyed by.

        Raises:
            RuntimeError: If the sensor has not initialized, or the environment has no pad.
        """
        if not self._pads:
            raise RuntimeError(f"tactile sensor {self.cfg.name!r} has no pad; it has not initialized")
        if not 0 <= int(env) < len(self._pads):
            raise RuntimeError(
                f"tactile sensor {self.cfg.name!r} has {len(self._pads)} pad(s) and environment {env} is not one"
            )
        pad = self._pads[int(env)]
        values = self.data.coat_points
        assert values is not None, "a read fills the vertices before it returns"
        pose = self._pose_values(int(env))
        return pad.state_of(values[int(env)].detach().cpu().numpy(), pad.world_frame(pose)), pad

    def _initialize_impl(self) -> None:
        """Binds this sensor to the pads the built model carries.

        Raises:
            RuntimeError: If the model carries no pad of this name, or carries a number of them that is not this
                sensor's environment count. Both are failures of a callback that ran in a window this module does not
                own, which is why they are read back rather than assumed — the pattern
                ``deps.newton_contact.hydroelastic_shape_indices`` established.
        """
        super()._initialize_impl()
        from sensetwin.sensors.tactile.backends.newton_pad import pads

        group = pads().get(self.cfg.name)
        if not group:
            raise RuntimeError(
                f"tactile sensor {self.cfg.name!r} was built and the model carries no pad of that name; the pads are "
                f"added in the MODEL_INIT window (`deps/newton_pad`), so either the run did not register this pad or "
                f"the solver is not one that keeps particles ({pads() and sorted(pads())})"
            )
        self._pads = tuple(group)
        # **The grid is the sensor's and not the asset's** (§14.1): a rig read from a file carries `PadGrid`'s own
        # 400 x 400, so the entry's grid is written onto it here — otherwise the renderer would cast at the resolution
        # the asset happens to declare while the sensor's config says otherwise, and nothing downstream could tell.
        self._rig = replace(read_pad(self.cfg.pad), grid=self.cfg.grid())
        if self._rig.mesh.n_vertices != self._pads[0].count:
            raise RuntimeError(
                f"tactile sensor {self.cfg.name!r} reads pad {self.cfg.pad!r} ({self._rig.mesh.n_vertices} vertices) "
                f"and the model's pad of that name owns {self._pads[0].count} particles; the sensor and the body are "
                f"describing two different meshes"
            )
        if len(self._pads) == 1 and self._num_envs > 1:
            # A pad the *world* holds has one body and therefore one entry however many environments there are, and
            # every environment reads it: `tools.diag_tactile`'s shape, and a legitimate scene.
            self._pads = tuple(self._pads * self._num_envs)
        if len(self._pads) != self._num_envs:
            raise RuntimeError(
                f"tactile sensor {self.cfg.name!r} has {self._num_envs} instance(s) and the model carries "
                f"{len(self._pads)} pad(s) of that name; one pad per environment is what a body-mounted pad is"
            )
        vertices = self._pads[0].count
        self._index = torch.tensor(
            [[pad.offset + i for i in range(vertices)] for pad in self._pads], dtype=torch.int64, device=self._device
        )
        self._data.coat_points = torch.zeros((self._num_envs, vertices, 3), dtype=torch.float32, device=self._device)
        self._data.pad_frame = torch.zeros((self._num_envs, 7), dtype=torch.float32, device=self._device)
        # The three asset constants :meth:`press` reads: the rest shape and the two masks, moved onto the device once
        # rather than per step. They are the asset's, so nothing can change them while a run is stepping.
        self._rest = torch.as_tensor(self._rig.rest_vertices(), dtype=torch.float32, device=self._device)
        self._stick = torch.as_tensor(self._rig.fabrication.stick, dtype=torch.bool, device=self._device)
        self._coat = torch.as_tensor(self._rig.fabrication.coat, dtype=torch.bool, device=self._device)
        # The pad's placement in the body's frame, for the same reason and with the same lifetime. `None` for a pad the
        # *world* holds, whose pose is the frame itself and needs no composition.
        placement = self._pads[0].placement
        if placement is not None:
            matrix = np.asarray(placement, dtype=np.float32)
            self._placement_rotation = torch.as_tensor(matrix[:3, :3], device=self._device)
            self._placement_position = torch.as_tensor(matrix[:3, 3], device=self._device)

    def _update_buffers_impl(self, env_mask: Any) -> None:
        """Gathers every outdated environment's pad out of the model's particle buffer.

        One ``index_select`` rather than a host round trip per environment: the pads' particle indices are a closed set
        the model does not change after ``finalize``, so they are built once (``self._index``) and the gather is a single
        device kernel.

        Args:
            env_mask: Which environments are ready to be read [-].
        """
        import warp as wp

        NewtonManager = resolve_symbol("NewtonManager")[0]
        state = NewtonManager.get_state_0()
        particles = wp.to_torch(state.particle_q)
        assert self._index is not None, "the index is built when the sensor initializes"
        values = torch.index_select(particles, 0, self._index.reshape(-1)).view(
            self._num_envs, self._pads[0].count, 3
        )
        bodies = wp.to_torch(state.body_q)
        rows = [pad.body_row for pad in self._pads]
        mask = wp.to_torch(env_mask).nonzero(as_tuple=False).reshape(-1)
        for env in mask.tolist():
            self._data.coat_points[env].copy_(values[env])
            row = rows[env]
            self._data.pad_frame[env].zero_()
            if row >= 0:
                self._data.pad_frame[env].copy_(bodies[row])

    def _pose_values(self, env: int) -> Any:
        """Returns one environment's pad pose as the seven numbers :func:`sensetwin.sensors.gel.pose_matrix` reads."""
        assert self._data.pad_frame is not None, "a read fills the pose before it returns"
        return self._data.pad_frame[env].detach().cpu().numpy()


class TactileKind(SensorKind):
    """The tactile kind: an entry is a gel pad on a body, and the sensor is the entity that reads it.

    The row :func:`sensetwin.sensors.kinds.sensor_kind` hands back for ``kind: tactile``. It is the third row and the
    first one whose sensor is **this framework's own class** rather than an upstream one: a pad is not a USD sensor of
    the scene, so the config it builds names :class:`TactileSensor` in this module.

    **It offers one role**, :data:`~sensetwin.sensors.kinds.ROLE_RECORD`: a pad is built and recorded, and it is not an
    observation group. That is the honest state of the tier — nothing trains on a pad yet, and the model tier's adapter
    refuses a sensed group that is not a camera — and the role is what a study declines a pad with when it wants the
    physics and not the picture.
    """

    name = "tactile"
    fields = TACTILE_FIELDS
    roles = (ROLE_OBSERVE, ROLE_RECORD)

    def frames(self, sensor: Any) -> Any:
        """Returns one picture per environment, ``(num_instances, height, width, 3)`` uint8: a pad's own output.

        A pad is not a camera and is not drawn by one, so its frame is its **own** renderer's picture
        (:func:`pad_picture`) — which is why a run records a pad's picture whatever its cameras are drawn by, and why
        the camera backend cannot make a pad disappear (`docs/sensors/tactile/README.md`). The batch axis is the recording's
        own shape rather than the read's: a pad is photographed one environment at a time (its plane is a cast per
        world), and a view a recording stores is ``(environments, height, width, 3)``.
        """
        return sensor.frames()

    def field(self, name: str) -> str:
        """Returns the scene entity one tactile entry becomes: ``tactile_<name>``."""
        return tactile_entity_name(name)

    def build(self, entry: SensorCfg, **context: Any) -> TactileSensorCfg:
        """Returns the sensor config one entry becomes.

        Args:
            entry: The tactile entry: the asset, the body it is glued to, the placement and the grid.
            **context: ``robot_prim_path``, the prim path the bound body is resolved under — the one thing a file cannot
                state, because it is where the *scene* spawns the robot rather than a fact about the sensor. The run's
                ``update_period`` [s] is handed here and **not read**: it is the cadence a *camera* renders at, and a pad
                is read rather than rendered (:data:`PAD_UPDATE_PERIOD` says what taking it cost).

        Returns:
            The sensor config, ready to be written into a scene as this entry's field.

        Raises:
            ValueError: If the entry states no asset or no body, from :func:`pad_spec`.
        """
        robot = str(context.get("robot_prim_path", "{ENV_REGEX_NS}/Robot"))
        spec = pad_spec(entry)
        grid = pad_grid(entry)
        # The bound body is found **at any depth**, because an asset is free to nest its links: the flat Panda mounts
        # every link under the previous one (`.../Robot/Geometry/panda_link0/.../panda_leftfinger`) where the Legacy
        # asset's jaws sat directly under `Robot/`. `TactileSensor` binds to its Newton VBD body by name via
        # `deps.newton_pad.pads()`, so `prim_path` only provides the per-environment instance count — and a count of
        # zero is a pad whose readings no environment asked for.
        prim_path = f"{robot}/.*{spec.bind}" if spec.bind.startswith("panda_") else robot
        return TactileSensorCfg(
            prim_path=prim_path,
            update_period=PAD_UPDATE_PERIOD if entry.update_period is None else float(entry.update_period),
            name=entry.name,
            pad=spec.pad,
            bind=spec.bind,
            pos=tuple(float(v) for v in spec.pos),
            rot=tuple(float(v) for v in spec.rot),
            width=grid.width,
            height=grid.height,
            pixel_size=grid.pixel_size,
            ray_start_level=grid.ray_start_level,
            depth_clip=grid.depth_clip,
            camera_level=grid.camera_level,
            renderer=tactile_renderer(entry.renderer),
            cast_at=tactile_cast(getattr(entry, "cast_at", "")),
            mlp=str(entry.mlp or ""),
            reference=str(entry.reference or ""),
            optical_backend=str(getattr(entry, "optical_backend", "") or ""),
            xense_serial=str(getattr(entry, "xense_serial", "") or ""),
            use_clean_bg=bool(getattr(entry, "use_clean_bg", False)),
        )


TACTILE_KIND: TactileKind = TactileKind()
"""The tactile kind, as the registry holds it [-]; see :class:`TactileKind`."""
