"""Bind thick two-sided, filtered fabric to the live particle deformation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pxr import Usd, UsdGeom

from sensetwin.content.towel_visual import TowelVisual


class DailyTowelVisual:
    """The approved terry towel, drawn from the cloth's live particle state.

    The towel's surfaces are authored into the live USD stage the renderer
    exports, and its per-frame points are written into that stage as well as
    through the native bindings, so a scene rebuilt after an appearance edit
    carries the cloth's current shape instead of its rest shape.
    """

    def __init__(
        self,
        env: Any,
        renderer: Any,
        points: np.ndarray,
        triangles: np.ndarray,
    ) -> None:
        """Authors the towel into the renderer's live stage."""
        if env.num_envs != 1:
            raise ValueError(
                "The free towel renderer requires exactly one physical "
                "environment"
            )
        self.renderer = renderer
        self.bound_epoch: int | None = None
        # Keep the approved workaround for missing arm meshes on stage reload.
        # Expand only visual instances; the built physics model is unchanged.
        robot = self.stage.GetPrimAtPath("/World/envs/env_0/Robot")
        for prim in list(Usd.PrimRange(robot)):
            if prim.IsInstance() and prim.GetName() == "visuals":
                prim.SetInstanceable(False)
        cfg = dict(
            grid=[env.cfg.cloth_grid_size] * 2,
            size_m=[0.37, 0.37],
            seed=31,
            terry_spacing_m=0.0013,
            terry_height_m=0.001,
            terry_yarn_width_m=0.00038,
            render_thickness_m=0.0036,
            collision_thickness_m=0.004,
            pile_mode="filtered",
            pile_compression=True,
            floor_z=0.02,
            device=env.device,
        )
        out = Path("temp/four-tasks/towel-material-square")
        out.mkdir(parents=True, exist_ok=True)
        # The single free sheet already uses world-space particle coordinates.
        self.visual = TowelVisual(
            self.stage, cfg, points, triangles, out, root="/World"
        )

    @property
    def stage(self) -> Any:
        """The live USD stage this visual authors into."""
        return self.renderer.stage

    def bind(self) -> None:
        """Creates the native bindings for the scene's current export."""
        if self.bound_epoch == self.renderer.export_epoch:
            return
        self.visual.bind(self.renderer.native)
        self.bound_epoch = self.renderer.export_epoch

    def update(self, points: np.ndarray) -> None:
        """Writes one frame's cloth shape into the stage and the bindings."""
        if self.bound_epoch != self.renderer.export_epoch:
            self._forget()
        self.visual.update(np.asarray(points, np.float32))
        self._write_stage()
        if self.bound_epoch is None and self.renderer.is_loaded:
            self.bind()

    def _write_stage(self) -> None:
        """Keeps the USD scene current as well as the GPU binding.

        A rebuilt scene is exported from this stage, so without this write an
        appearance edit would put the cloth back into its undeformed state.
        """
        for path, name, value in self.visual.updates:
            prim = self.stage.GetPrimAtPath(path)
            prim.GetAttribute(name).Set(value)
            if name == "points":
                extent = np.stack((value.min(0), value.max(0)))
                UsdGeom.Boundable(prim).CreateExtentAttr(extent)

    def _forget(self) -> None:
        """Drops bindings whose scene was replaced; those handles are gone."""
        self.visual.bindings = []
        self.bound_epoch = None

    def close(self) -> None:
        """Releases the native bindings this visual still owns."""
        if self.bound_epoch == self.renderer.export_epoch:
            self.visual.close()
        else:
            self.visual.bindings = []
        self.bound_epoch = None
