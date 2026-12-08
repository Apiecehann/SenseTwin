"""Rail model support coupling: baseplate and bench coordinates."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AUDIO_BAND_HZ, PI
from dataclasses import replace
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec, _body_material
from .plate import _plate_f, _table_modes


def _rail_supports(m):
    """Couple the baseplate and bench support coordinates to the slab."""
    from scipy.linalg import block_diag
    geom, table, mass = m.geom, m.table, m.mass
    bench = _body_material(table) if table else None
    tm = list(_table_modes(bench,replace(table,shape="flat_plate"))) if table else []
    # Symmetric bending coordinates of a separate baseplate. Both
    # rail lines sample its displacement, averaged over their loaded width.
    has_base = bool(geom.fixture_footprint_m and geom.fixture_thickness_m)
    moving_mass = mass + geom.fixture_mass_kg
    translation = m.translation
    if has_base:
        steel = resolve_si_material("steel")
        lx,ly = geom.fixture_footprint_m
        gauge = geom.fixture_thickness_m
        base_mass = steel.density_kg_m3*lx*ly*gauge
        rail_mass = max(0.,geom.fixture_mass_kg-base_mass)
        base = BodyGeometrySpec(steel.name,"flat_plate",base_mass,(lx,ly,gauge))
        # Symmetric baseplate families receive the combined reactions of
        # the two rails. Resolve bending wavelengths down to four gauges.
        orders = [(m,n,_plate_f(steel,base,m,n))
                  for m in range(1,1+math.ceil(lx/(2*gauge)),2)
                  for n in range(1,1+math.ceil(ly/(2*gauge)),2)]
        orders = [row for row in orders if row[2]<=AUDIO_BAND_HZ]
        bm,bn,base_f = np.asarray(orders).reshape(-1,3).T
        at_rail = np.cos(PI*bm*m.span/(2*lx))*np.sinc(bn*m.width/(2*ly))
        base_mean = np.sinc(bm/2)*np.sinc(bn/2)
        mb = base_mass/4
        cross = np.outer(translation,at_rail)
        base_inertia = mb*np.eye(len(base_f))+(mass+rail_mass)*np.outer(at_rail,at_rail)
        m.inertia = np.block([[m.inertia,cross],[cross.T,base_inertia]])
        m.stiffness = block_diag(m.stiffness,np.diag(mb*(2*PI*base_f)**2))
        translation = np.r_[translation,base_mass*base_mean+(mass+rail_mass)*at_rail]
        m.pickup = np.column_stack((m.pickup,np.broadcast_to(at_rail,(len(m.points),len(base_f)))))
        m.steel, m.gauge, m.lx, m.ly = steel, gauge, lx, ly
        m.bm, m.bn, m.base_f, m.at_rail, m.base_mean = bm, bn, base_f, at_rail, base_mean
        m.mb, m.rail_mass = mb, rail_mass
    m.has_base = has_base
    m.tm = tm
    m.moving_mass = moving_mass
    m.translation = translation
    m.bench = bench
    if tm:
        mm,nn,f = np.array(tm).T
        m.ns, m.nt = mm, nn
        tx,ty,_ = table.dims_m
        bx,by = geom.fixture_offset_m
        lx,ly = geom.fixture_footprint_m or (m.span,m.width)
        foot = (np.sin(mm*PI*(.5+bx/tx))*np.sin(nn*PI*(.5+by/ty))
                *np.sinc(mm*lx/(2*tx))*np.sinc(nn*ly/(2*ty)))
        mt = table.mass_kg/4
        m.stiffness = block_diag(m.stiffness,np.diag(mt*(2*PI*f)**2))
        cross = np.outer(translation,foot)
        m.inertia = np.block([[m.inertia,cross],[cross.T,mt*np.eye(len(f))+moving_mass*np.outer(foot,foot)]])
        m.pickup = np.column_stack((m.pickup,np.broadcast_to(foot,(len(m.points),len(foot)))))
        m.foot, m.tx, m.ty, m.mt, m.bx, m.by = foot, tx, ty, mt, bx, by
    m.support_count = len(translation)
