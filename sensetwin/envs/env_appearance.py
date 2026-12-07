"""Drawing an appearance into whichever mechanism the run's cameras read.

The paint, the maps, the light rig and the sky are written through the tracer's own arrays or through the stage's prims
and materials, and :meth:`_AppearanceDraw.draw_appearance` is the public half of the reset chain's draw — the reset
passes the one decision it owns, whether the flight's lighting is redrawn, and a replay calls the same code with a
generator of its own.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from sensetwin.sensors.vision.appearance import write_light_rig, write_paint, write_sky, write_texture
from sensetwin.sensors.vision.stage_appearance import write_light_rig as write_stage_rig, write_paint as write_stage_paint, write_sky as write_stage_sky, write_texture as write_stage_texture
from sensetwin.envs.appearance import draws_lighting, sample_lighting, sample_paint, sample_texture


class _AppearanceDraw:
    def draw_appearance(
        self,
        *,
        worlds: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
        redraw_lighting: bool = False,
    ) -> None:
        """Draws an appearance into the renderer: the paint and maps of ``worlds``, and the rig when asked.

        The public half of the reset chain's draw and the *same code*, so a replay's appearance and an episode's
        appearance cannot be two implementations that agree: :meth:`_draw_appearance` calls this and passes the one
        decision the reset chain owns. A run that states no appearance returns having done nothing, exactly as an
        untouched :class:`~tasks.appearance.AppearanceCfg` does.

        Args:
            worlds: The environments to draw for [-], or ``None`` for every one of them. A row in another environment
                keeps the paint and the map it has.
            generator: The stream to draw from, or ``None`` for the global one. A caller that wants a variant it can
                reproduce states its own generator here — the reset chain passes nothing, because the runner seeds the
                global stream per trial and an episode's look is a function of that seed
                (`docs/envs/appearance.md`).
            redraw_lighting: Whether to write the light rig, which is **scene-wide**: one array for every environment,
                so redrawing it is a decision about the flight rather than about the worlds passed. Off by default
                because the reset chain owns that decision (it draws a rig when
                :func:`tasks.appearance.draws_lighting` says the scene's lighting becomes this flight's), and a caller
                asking for a *new look* passes it.

        Raises:
            ValueError: If a world is not one of the environment's.
        """
        if generator is not None and getattr(self,"_scenery_installed",False):
            from sensetwin.envs.scenes.scenery import draw_scenery
            draw_scenery(self,generator,list(range(self.num_envs)) if worlds is None else self._checked_worlds(worlds))
        cfg = self._appearance_cfg
        if cfg is None:
            return
        covered = list(range(self.num_envs)) if worlds is None else self._checked_worlds(worlds)
        if self._stage is not None:
            stage_generator = generator
            if self._appearance is not None:
                # Each mechanism has different surface indices, but both draw
                # from the same RNG state. Consume the caller's stream once.
                stage_generator = torch.Generator(
                    device=generator.device if generator is not None else "cpu"
                )
                stage_generator.set_state(
                    generator.get_state() if generator is not None else torch.get_rng_state()
                )
            self._draw_stage_appearance(
                cfg, covered, generator=stage_generator, redraw_lighting=redraw_lighting
            )
        if self._appearance is None:
            return
        painted = sample_paint(cfg, self._paint_targets, worlds=covered, generator=generator)
        if painted:
            write_paint(self._appearance, painted)
        drawn = sample_texture(cfg, self._texture_targets, worlds=covered, generator=generator)
        if drawn:
            write_texture(self._appearance, drawn)
        if redraw_lighting:
            write_light_rig(
                self._appearance,
                sample_lighting(cfg.lighting, worlds=range(self.num_envs), generator=generator),
                origins=self.scene.env_origins.tolist(),
            )
            self._lighting_drawn = True
        write_sky(self._appearance, self._sky_rows)

    def _checked_worlds(self, worlds: Sequence[int]) -> list[int]:
        """Returns the environments a draw covers, refusing one the scene does not have.

        Raises:
            ValueError: If a world is outside ``[0, num_envs)``, naming it: a write to a row that does not exist would
                land in another environment's paint rather than nowhere.
        """
        resolved = [int(world) for world in worlds]
        outside = [world for world in resolved if not 0 <= world < self.num_envs]
        if outside:
            raise ValueError(
                f"appearance was drawn for environment(s) {outside}, which are not among this scene's "
                f"{self.num_envs}; a shape's colour row and a map's table row are per (shape, world)"
            )
        return resolved

    def _draw_appearance(self, ids: torch.Tensor) -> None:
        """Draws this episode's paint and maps, this flight's lighting, and the sky's level into the tracer.

        Called at the end of the reset chain — after the family has resampled its own layout — and from the same random
        stream, so an episode's appearance is a function of the trial's seed and the config exactly as its layout is
        (``docs/envs/appearance.md``). The paint and the maps are drawn for the environments this reset covers; the rig is drawn
        when :func:`tasks.appearance.draws_lighting` says the scene's lighting becomes this flight's, which is once per
        flight for ``mode="wave"`` because the tracer's light array is scene-wide; and the sky's level is written last
        and on **every** reset, because it is the reciprocal of the light the tracer is actually holding — one colour row,
        and the number that makes the ball's map draw as itself rather than as a lit dome.

        Args:
            ids: The environments being reset.
        """
        cfg = self._appearance_cfg
        if cfg is None:
            return
        worlds = [int(index) for index in ids.tolist()]
        self.draw_appearance(
            worlds=worlds,
            redraw_lighting=draws_lighting(cfg.lighting, worlds=worlds, drawn=self._lighting_drawn),
        )

    def _draw_stage_appearance(
        self,
        cfg: Any,
        worlds: Sequence[int],
        *,
        generator: torch.Generator | None = None,
        redraw_lighting: bool = False,
    ) -> None:
        """Draws one episode's appearance into the **stage**, for a backend that reads it instead of the tracer.

        The same draws, the same order and the same scope as the tracer's half — the paint and the maps per environment
        this reset covers, the rig once per flight, the sky on every reset — and the differences are the backend's:
        a paint is a primvar and a material rather than a colour row, a map is a file the material's texture reads, a
        rig moves prims the *scene* built (a light authored at a reset does not reach the frame, which is measured in
        :mod:`sensetwin.sensors.stage_appearance`), and the sky is the dome.

        **A draw that wrote nothing rebuilds nothing.** The paint and the maps answer with the rows an entry that is
        actually drawn names, the rig only when this reset is one of its draw moments, and the sky once, because its
        values are the config's rather than a draw: a run that states no range passes through here on every reset
        without paying for a scene rebuild (:mod:`sensetwin.sensors.vision.stage_reload`).

        Args:
            cfg: The appearance config.
            worlds: The environments being reset [-].
            generator: The stream to draw from, or ``None`` for the global one.
            redraw_lighting: Whether to write the rig, as :meth:`draw_appearance` states it.
        """
        stage = self._stage
        painted = sample_paint(cfg, getattr(self, "_stage_paint_targets", self._paint_targets), worlds=worlds, generator=generator)
        if painted:
            write_stage_paint(stage.stage, painted, stage.paths)
        drawn = sample_texture(cfg, getattr(self, "_stage_texture_targets", self._texture_targets), worlds=worlds, generator=generator)
        if drawn:
            # A map is a *pattern over* the row's colour on the tracer, and the material's texture is the albedo here,
            # so the colour it is composed with is the one this episode painted where it painted one.
            colours = {row.index: row.colour for row in stage.rows}
            colours.update({state.index: state.colour for state in painted})
            write_stage_texture(stage.stage, drawn, stage.paths, colours=colours)
        if redraw_lighting:
            write_stage_rig(
                stage.rig,
                sample_lighting(cfg.lighting, worlds=range(self.num_envs), generator=generator),
                origins=self.scene.env_origins.tolist(),
                # A sky is drawn *on* the dome, so a run that states one keeps the dome lit; a rig alone replaces the
                # scene's own light, the way the tracer's rig replaces the renderer's own.
                replace_dome=cfg.sky is None,
            )
            self._lighting_drawn = True
        sky_drawn = cfg.sky is not None and not self._sky_drawn
        if sky_drawn:
            write_stage_sky(
                stage.stage, cfg.sky, dome=stage.rig.dome, image=cfg.sky.image
            )
            self._sky_drawn = True

        # A renderer that snapshots the stage into its own runtime sees the edits
        # above only after that scene is exported again.
        if painted or drawn or redraw_lighting or sky_drawn:
            from sensetwin.sensors.vision.stage_reload import (
                refresh_stage_views,
            )

            refresh_stage_views(self)
