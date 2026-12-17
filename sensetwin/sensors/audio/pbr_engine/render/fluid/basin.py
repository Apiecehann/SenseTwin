"""Fluid basin stir rendering."""
from __future__ import annotations

import numpy as np
from typing import Any
from scipy.signal import butter, sosfilt

from ...core.constants import SR
from ...core.observation import CausalSceneObservation
from ..constants import GLOBAL_MIC_GAIN
from ..pressure_budget import pcm_samples
from ..kernels.fluid import film_drain
from ..kernels.modes import (
    current_listener, listener_anchor, project_source,
    statistical_power_sum,
)
from .basin_bed import _basin_bed
from .basin_parts import (
    _basin_cavities,
    _basin_meta,
    _basin_native,
    _basin_run,
    _basin_spray,
    _basin_wall,
    _fluid_scales,
)

class FluidBasinMixin:
    def _render_fluid_basin_stir(
        self,
        obs: CausalSceneObservation,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        listener_anchor(obs, "liquid", "basin", "vessel", "cup")
        s = _fluid_scales(obs)
        run = _basin_run(obs, s)
        film_count = 0
        out = run.zero.copy()
        if obs.fluid_submode == "viscous_lift":
            pressure, film_count = film_drain(obs, SR)
            out = GLOBAL_MIC_GAIN * pressure
        if obs.fluid_submode != "viscous_lift" or run.drops:
            _basin_cavities(run)
            _basin_wall(self, run)
            native = _basin_native(self, run)
            lowpassed = sosfilt(
                butter(2, max(220.0, run.cutoff), fs=SR, output="sos"),
                native,
            )
            if current_listener() is None:
                out = out + GLOBAL_MIC_GAIN * run.transfer * lowpassed
                out = out + _basin_spray(run)
                out = out + _basin_bed(run)
            else:
                tracks = [out/GLOBAL_MIC_GAIN, project_source(
                    run.transfer*lowpassed, obs, "liquid", "basin")]
                tracks.extend(project_source(
                    track/GLOBAL_MIC_GAIN, obs, "liquid", "basin")
                    for track in (_basin_spray(run), _basin_bed(run)))
                out = GLOBAL_MIC_GAIN*statistical_power_sum(tracks)
        spatial = current_listener() is not None
        discrete = self._mix_fluid_discrete_events(obs, out, spatial=spatial)
        if spatial:
            out = GLOBAL_MIC_GAIN*statistical_power_sum((
                out/GLOBAL_MIC_GAIN, discrete/GLOBAL_MIC_GAIN))
        shaped = pcm_samples(out)
        return shaped, _basin_meta(obs, s, film_count)
