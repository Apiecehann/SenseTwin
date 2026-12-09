"""Body resonator stages: structural loss factors per mode family."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import PI
from ...core.shapes import SHELLS
from .families import TABLE_LABELS


def _resting_cylinder(state) -> bool:
    """Upright vessel standing on its foot."""
    return (state.geom.shape == "open_cyl_vessel"
            and state.geom.support_boundary == "table_resting")


def _tabletop_loss(state, row_loss):
    """The bench modes carry their own material loss plus their row loss."""
    table = state.tabletop
    exponent = state.table_mat.eta_freq_exp
    return (state.table_mat.loss_factor_eta
            *(np.maximum(state.f[table], 1.)/250.)**exponent
            + row_loss[table] + state.table_mat.loss_factor_eta + .004)


def _base_contact_loss(state, eta, non_table) -> None:
    """Base contact samples the bending boundary layer of the upright wall."""
    edge_length = (math.sqrt(state.x*state.z)
                   /(3*(1-state.mat.poisson**2))**.25)
    state.base_share = min(1., edge_length/state.y)
    eta[non_table] += state.base_share*math.sqrt(2*state.mat.loss_factor_eta)
    if state.table_mat is not None:
        eta[non_table] += state.base_share*state.table_mat.loss_factor_eta


def _boundary_loss(state, eta, non_table) -> None:
    """Resting and clamped feet, and the gauge share of a fixed member."""
    if state.geom.support_boundary in {"table_resting", "edge_clamped"}:
        eta[non_table] += state.mat.loss_factor_eta + .004
    if (state.geom.support_boundary
            in {"fixed_static", "wire_rack", "rail_supported"}
            and state.geom.shape not in SHELLS):
        eta[non_table] += min(.15, state.geom.dims_m[2]
                              /max(state.geom.dims_m))


def _foot_loss(state, eta, non_table) -> None:
    """Loss added by the foot contact, whichever boundary it is."""
    if _resting_cylinder(state):
        _base_contact_loss(state, eta, non_table)
        return
    _boundary_loss(state, eta, non_table)


def _bowl_joint_loss(state, eta, non_table) -> None:
    """Flexural strain near the foot of a ceramic or glass bowl."""
    if not (state.geom.shape == "thin_bowl_shell"
            and state.mat.category in {"ceramic", "glass"}):
        return
    state.joint_loss = {"table_resting": .025, "wire_rack": .014,
                        "fixed_static": .025}.get(
                            state.geom.support_boundary, 0.)
    if state.joint_loss:
        # The boundary layer width is sqrt(R*h).
        eta[non_table] += state.joint_loss + math.sqrt(
            state.mat.loss_factor_eta*state.geom.dims_m[2]
            /state.geom.radius_m)


def _seam_loss(state, eta, non_table) -> None:
    """Glued edges return a bending wave that adds flexural work."""
    if state.geom.shape != "closed_hollow_box" or state.backed_rubber:
        return
    eta[non_table] += 2*state.seam_share*math.sqrt(
        2*state.mat.loss_factor_eta/state.shear_axes[-1])


def _structural_loss(state):
    """Structural damping of every mode before radiation is added."""
    row_loss = np.array([row.extra_eta for row in state.modes], dtype=float)
    eta = (state.mat.loss_factor_eta
           * (np.maximum(state.f, 1.)/250.)**state.mat.eta_freq_exp
           + row_loss)
    if np.any(state.tabletop) and state.table_mat is not None:
        eta[state.tabletop] = _tabletop_loss(state, row_loss)
    non_table = ~state.tabletop
    _foot_loss(state, eta, non_table)
    _bowl_joint_loss(state, eta, non_table)
    _seam_loss(state, eta, non_table)
    structural = ~np.isin(state.labels, (*TABLE_LABELS, "air_column"))
    if state.geom.support_boundary != "free":
        eta[structural] *= state.structural_damping_scale
    if _resting_cylinder(state):
        eta[non_table] += (state.base_share*state.geom.mount_damping_ns_m
                           /(2*PI*state.f[non_table]*state.mass[non_table]))
    return eta


def _nested_shell(state) -> bool:
    """Free shell whose rim rests inside another vessel."""
    if state.geom.support_boundary == "nested_in_vessel":
        return True
    return bool(state.contact_load
                and state.contact_load[0].support_boundary
                == "nested_in_vessel")
