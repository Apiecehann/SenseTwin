"""Rail model radiation and damping projection."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI, RHO_AIR
from .plate import _plate_scale, _wood_axes


def _rail_aperture(m):
    """Build the Rayleigh aperture projector onto the one-metre microphone."""
    def aperture(sx,sy,dx,dy,z,shapes):
        def nodes(span):
            return np.polynomial.legendre.leggauss(max(16, math.ceil(m.k.max()*span/PI)+12))
        qx,wx = nodes(sx)
        qy,wy = nodes(sy)
        x,y = np.meshgrid(qx*sx/2+dx,qy*sy/2+dy,indexing="ij")
        x,y = x.ravel(),y.ravel()
        dist = np.sqrt((x-m.cos_x)**2+(y-m.cos_y)**2+(z-1/math.sqrt(3))**2)
        measure = sx*sy/4*np.outer(wx,wy).ravel()/dist
        basis = shapes(x,y)*measure[:,None]
        return basis.T @ np.exp(-1j*(dist[:,None]-1)*m.k)
    return aperture


def _rail_radiate(m):
    """Solve the coupled eigenproblem and project modal volume velocity."""
    from scipy.linalg import eigh
    eigenvalues, modes = eigh(m.stiffness,m.inertia)
    audible = (eigenvalues > 0) & (eigenvalues <= (2*PI*AUDIO_BAND_HZ)**2)
    f = np.sqrt(eigenvalues[audible])/(2*PI)
    modes = modes[:,audible]
    m.f, m.modes = f, modes
    if not f.size:
        return False
    # Mass-normalized coordinates give each native oscillator unit generalized
    # inertia. Reciprocal drive and radiation retain the eigenvector's sign.
    m.drive = m.pickup @ modes
    m.k = 2*PI*f/C_AIR
    # Coherent Rayleigh projection toward a one-metre elevated microphone.
    # Use wavelength-adaptive Gauss-Legendre quadrature so high-frequency
    # modes (k*L >> 24) do not suffer spatial aliasing.
    from numpy.polynomial.legendre import leggauss
    m.cos_x, m.cos_y = 1/math.sqrt(3),-1/math.sqrt(3)
    n_qx = max(24, int(math.ceil(float(m.k.max())*m.length/PI))+16)
    n_qy = max(24, int(math.ceil(float(m.k.max())*m.width/PI))+16)
    qx_r, wx_r = leggauss(n_qx)
    qy_r, wy_r = leggauss(n_qy)
    w_rad = np.outer(wx_r, wy_r).ravel()/4.0
    xx_r = np.array([p(qx_r) for p in m.xb])
    yy_r = np.array([p(qy_r) for p in m.yb])
    phi_rad = np.einsum("ik,jl->klij", xx_r, yy_r).reshape(len(w_rad), -1)
    xq, yq = np.meshgrid(qx_r*m.length/2, qy_r*m.width/2, indexing="ij")
    ray = (xq*m.cos_x+yq*m.cos_y).ravel()
    distance = np.sqrt(1+xq.ravel()**2+yq.ravel()**2-2*ray)
    phase = np.exp(-1j*(distance[:,None]-1)*m.k)/distance[:,None]
    volume = np.sum(m.area*w_rad[:,None]*(phi_rad @ modes[:m.board_count])*phase,axis=0)

    # Project all exposed faces to the same point. A moving surface below
    # the slab has a different delay, and its hidden area does not radiate.
    aperture = _rail_aperture(m)
    m.uniform_board = m.area*(w_rad @ phase)
    base_share = np.zeros_like(f)
    table_z = -m.h
    translated_area = m.uniform_board
    if m.has_base:
        base_modes = modes[m.board_count:m.support_count]
        base_z = -(m.h+2*(m.geom.rail_radius_m or 0.))
        table_z = base_z-m.gauge
        def base_shapes(x,y):
            flex = np.cos(PI*x[:,None]*m.bm/m.lx)*np.cos(PI*y[:,None]*m.bn/m.ly)
            return np.column_stack((np.ones(len(x)),flex))
        exposed = (aperture(m.lx,m.ly,0.,0.,base_z,base_shapes)
                   - aperture(m.length,m.width,0.,0.,base_z,base_shapes))
        translated_area = m.uniform_board+exposed[0]
        volume += np.sum((exposed[1:]+m.at_rail[:,None]*m.uniform_board)*base_modes,axis=0)
        base_share = m.mb*np.sum(base_modes**2,axis=0)
    bench_share = np.zeros_like(f)
    if m.tm:
        def table_shapes(x,y):
            return (np.sin(PI*((x[:,None]+m.bx)/m.tx+.5)*m.ns)
                    *np.sin(PI*((y[:,None]+m.by)/m.ty+.5)*m.nt))
        shadow_x,shadow_y = m.geom.fixture_footprint_m or (m.length,m.width)
        bench_aperture = (aperture(m.tx,m.ty,-m.bx,-m.by,table_z,table_shapes)
                          - aperture(shadow_x,shadow_y,0.,0.,table_z,table_shapes)
                          +m.foot[:,None]*translated_area)
        volume += np.sum(bench_aperture*modes[m.support_count:],axis=0)
        bench_share = np.sum((modes[m.support_count:]**2)*m.mt,axis=0)
    m.volume, m.translated_area, m.base_share, m.bench_share = volume, translated_area, base_share, bench_share
    m.gain = RHO_AIR*f*volume
    m.resistance = 2*PI*abs(m.gain)**2/AIR_IMPEDANCE
    return True


def _rail_damp(m):
    """Compute radiation and support-loss damping, then the RT60 bank."""
    f, gain, omega = m.f, m.gain, 2*PI*m.f
    m.eta_rad = m.resistance/omega
    m.eta_struct = m.mat.loss_factor_eta*(f/250.)**m.mat.eta_freq_exp
    # Energy flux into the grounded support. Bending waves travel at
    # 2*sqrt(beta*omega). Integrate their incident normal velocity over
    # directions; divide the energy leakage rate by two for amplitude.
    board_share = np.maximum(0.,1-m.bench_share-m.base_share)
    beta = math.sqrt(m.d11*m.area/m.mass)
    z_board = 8*m.mass/m.area*beta*m.et**.25
    if m.has_base:
        beta_base = _plate_scale(m.steel,m.gauge)
        z_base = 8*m.steel.density_kg_m3*m.gauge*beta_base
        transmission = 4*z_board*z_base/(z_board+z_base)**2
        if m.geom.rail_radius_m:
            # Each bearing spring terminates in the base's bending-wave
            # impedance. Only relative velocity at the two rail lines can
            # deliver power through them. A nodal rail dissipates no work.
            z_rail = z_base/2
            resistance_rail = z_rail/(1+(omega*z_rail/m.line_k)**2)
            rail_speed_sq = sum((m.w_line/2) @ (bearing @ m.modes[:m.board_count])**2
                                for bearing in m.bearings)
            gamma = resistance_rail*rail_speed_sq/2
            # Rotation of the lower face produces tangential motion even
            # at a normal-displacement node. The sticking contact and steel
            # rail act as a spring in series with a shear-wave termination.
            shear_speed = m.steel.wave_speed_m_s/math.sqrt(2*(1+m.steel.poisson))
            z_t = m.steel.density_kg_m3*shear_speed*PI*m.geom.rail_radius_m**2
            k_t = m.line_k*2*(1-m.mat.poisson)/(2-m.mat.poisson)
            slip_sq = sum((m.w_line/2) @ ((m.h/2)*(slope @ m.modes[:m.board_count]))**2
                          for slope in m.rotations)
            gamma += slip_sq*z_t/(2*(1+(omega*z_t/k_t)**2))
        else:
            gamma = board_share*2*np.sqrt(beta*omega)/(PI*m.span)*transmission
    else:
        gamma = np.zeros_like(f)
    if m.tm:
        beta_table = _plate_scale(m.bench,m.table.dims_m[2])
        eta_t = _wood_axes(m.bench)[0][2]
        gamma += m.bench_share*2*np.sqrt(beta_table*omega)/PI*(1/m.tx+eta_t**.25/m.ty)
        if m.has_base:
            z_table = 8*m.table.mass_kg/m.table.area_m2*beta_table*eta_t**.25
            # Work on the bench depends on the net normal velocity applied
            # by the steel footprint. Higher opposing lobes largely cancel.
            gamma += z_table*(m.base_mean @ m.modes[m.board_count:m.support_count])**2/2
    m.eta_struct = m.eta_struct + 2*gamma/omega
    m.eta = m.eta_struct * float(m.structural_damping_scale) + m.eta_rad
    m.rt = np.log(1000)/(PI*f*m.eta)
    m.labels = tuple("rail_bench" if share>.5 else ("baseplate" if bs>.5 else "rail_plate")
                     for share,bs in zip(m.bench_share,m.base_share))
    m.sign = np.where(gain.real<0,-1.,1.)
