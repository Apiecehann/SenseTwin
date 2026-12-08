"""Planar rotational wood spin branch."""
from __future__ import annotations

import math
import numpy as np

from .context import SceneFinished
from .constants import SR
from .dsp import _causal_hold_to_48k, _causal_one_pole_lp


def _stage_wood_spin(ctx):
    """Render planar rotational wood spin."""
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    if not np.any(ctx.in_win_d) or float(np.max(ctx.pw_d[ctx.in_win_d])) <= 1.0e-8:
        raise SceneFinished(ctx.observation(mechanism_kind="planar_guided_slide", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    held_pw = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    cadence = float(ctx.drv["dt"].item()) if "dt" in ctx.drv else 1/SR
    if not math.isfinite(cadence) or cadence <= 0:
        raise ValueError("Invalid driver cadence")
    face_radius = ctx.spec_radius_m or (min(ctx.specimen_dims[:2])/2 if ctx.specimen_dims else None)
    tau = cadence
    if face_radius and ctx.contact_mu > 0.:
        # For a circular face, I=mR?/2 and Coulomb torque=2*mu*N*R/3.
        # Use the time for friction to change the angle by one radian.
        tau = max(cadence, math.sqrt(1.5*face_radius/(9.81*ctx.contact_mu)))
    ctx.pw_48k = _causal_one_pole_lp(held_pw, max(tau, 1/SR))
    ctx.load_48k = np.where(ctx.pw_48k > 1.0e-8, max(float(ctx.mass_kg), 1.0e-4) * 9.81, 0.0)
    ctx.traction = ctx.contact_mu * ctx.load_48k
    ctx.slip_48k = np.divide(ctx.pw_48k, ctx.traction, out=np.zeros_like(ctx.pw_48k), where=ctx.traction > 0.0)
    raise SceneFinished(ctx.observation(
        mechanism_kind="planar_guided_slide",
        slide_submode="wood_spin",
        specimen_dims_m=ctx.specimen_dims,
        support_dims_m=ctx.support_dims,
        table_dims_m=ctx.table_dims,
        contact_mu=ctx.contact_mu,
        contact_kd=ctx.contact_kd,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="hardwood",
        secondary_material="wood_medium",
        mass_kg=ctx.mass_kg,
        support_length_m=ctx.support_length_m,
        load_n_48k=ctx.load_48k,
        slip_speed_48k=ctx.slip_48k,
        travel_speed_48k=ctx.slip_48k,
        power_w_48k=ctx.pw_48k,
        provenance_note="planar_wood_rotational_spin",
    ))

