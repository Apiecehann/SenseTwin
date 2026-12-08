"""Fluid basin stir rendering."""
from __future__ import annotations

import numpy as np
from typing import Any
from scipy.signal import butter, sosfilt

from ...core.constants import SR
from ...core.observation import CausalSceneObservation
from ..constants import GLOBAL_MIC_GAIN
from ..kernels.fluid import film_drain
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
            out = out + GLOBAL_MIC_GAIN * run.transfer * lowpassed
            out = out + _basin_spray(run)
            out = out + _basin_bed(run)
        self._mix_fluid_discrete_events(obs, out)
        shaped = (0.89 * np.tanh(out / 0.89)).astype(np.float32)
        return shaped, _basin_meta(obs, s, film_count)
