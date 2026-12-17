"""Impact-run finalization and CPU views for acoustic drains."""
from __future__ import annotations

import numpy as np
import warp as wp

from . import newton_contact_accumulator_kernels as kernels


def finalize_runs(accumulator):
    scratch = accumulator._run_scratch
    inputs = [
        accumulator.impact_run_capacity,
        *(accumulator._arrays[name]
          for name in ("world", "shape0", "shape1")),
        *(scratch[name] for name in (
            "active_substep", "first_positive_substep",
            "first_positive_normal_impulse_ns",
            "first_positive_closing_speed_m_s", "midpoint_world_m",
            "normal_a_to_b", "peak_substep_normal_impulse_ns",
            "peak_substep_index", "rise_normal_impulse_ns",
            "peak_normal_force_n", "post_peak_relative_velocity_m_s",
            "post_peak_relative_angular_velocity_rad_s")),
        accumulator._run_states, accumulator._run_indices,
    ]
    outputs = [*(accumulator._run_arrays[name]
                 for name in kernels.RUN_FIELDS),
               accumulator._drain_arrays["overflowed"],
               accumulator._drain_arrays["dropped_impact_runs"]]
    wp.launch(
        kernels.finalize_pair_impact_runs, dim=accumulator.pair_capacity,
        inputs=inputs, outputs=outputs, device=accumulator.device,
    )
    wp.copy(accumulator._drain_arrays["impact_run_count"],
            accumulator._run_indices)


def run_views(accumulator):
    views = {f"run_{name}": array.numpy()
             for name, array in accumulator._run_arrays.items()}
    count = min(int(accumulator._drain_arrays["impact_run_count"].numpy()[0]),
                accumulator.impact_run_capacity)
    return {**views, "impact_run_count": np.asarray([count])}
