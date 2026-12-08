"""Rail for the layer2 physics package."""
from __future__ import annotations

from ..common import *  # noqa: F401,F403
from ..body import BodyGeometrySpec, _body_material
from ..contact import reduced_modulus
from .plate import *  # noqa: F401,F403
from .plate import (_block_frequencies, _lid_modal_mass,
                    _loaded_cushion_modes, _plate_area_mean, _plate_f,
                    _plate_is_clamped, _plate_modal_mass, _plate_phi,
                    _plate_scale, _sealed_lid_modes, _table_modes,
                    _wood_axes, cantilever_bank, plate_work_fraction)

def _wall_resonator(mat, geom, points, table, damping_scale):
    """Mindlin plate with displacement and both rotations fixed only at the foot."""
    width, height, gauge = geom.dims_m
    gauge = geom.wall_thickness_m or gauge
    # Tensor-product Ritz basis. Multiplying by height coordinate enforces
    # the three essential conditions. The free sides and top have natural
    # zero moment/shear conditions in the weak form. Independent rotations
    # retain the shear displacement of a thick cantilever near its clamp.
    order = 6
    nodes, weights = legendre.leggauss(order+1)
    coeff = np.eye(order)
    basis = legendre.legval(nodes, coeff).T
    deriv = legendre.legval(nodes, legendre.legder(coeff)).T
    u = (nodes[:, None]+1)/2
    shape = np.kron(basis, u*basis)
    dx = np.kron(2*deriv/width, u*basis)
    dz = np.kron(basis, (basis+2*u*deriv)/height)
    area = geom.area_m2
    quad = np.kron(weights, weights)*area/4
    def integral(a, b):
        return a.T @ (quad[:, None]*b)

    # Upright stock: longitudinal grain along the cantilever, tangential
    # across its width, radial through its gauge. Contact indentation is
    # transverse to the face and does not set its bending modulus.
    axes, shear = _wood_axes(mat)
    young = geom.flexural_modulus_pa or mat.youngs_pa
    dz_bend = young*gauge**3/(12*(1-mat.poisson**2*axes[2]))
    dx_bend = axes[2]*dz_bend
    twist = young*shear[2]*gauge**3/12
    sx, sz = (5/6)*young*gauge*shear[[1, 0]]
    gram = integral(shape, shape)
    xx, zz, xz = integral(dx, dx), integral(dz, dz), integral(dx, dz)
    wx, wz = -sx*integral(dx, shape), -sz*integral(dz, shape)
    cross = mat.poisson*dx_bend*xz + twist*xz.T
    stiffness = np.block([[sx*xx + sz*zz, wx, wz],
                          [wx.T, dx_bend*xx + twist*zz + sx*gram, cross],
                          [wz.T, cross.T, dz_bend*zz + twist*xx + sz*gram]])
    areal_mass = geom.mass_kg/area
    inertia = np.kron(np.diag([1., gauge**2/12, gauge**2/12]), areal_mass*gram)
    mode_count = 12  # same modal truncation as the horizontal plate bank
    omega2, vectors = eigh(stiffness, inertia, subset_by_index=(0, mode_count-1))
    audible = (omega2 > 0) & (omega2 <= (2*PI*AUDIO_BAND_HZ)**2)
    omega = np.sqrt(omega2[audible])
    hz = omega/(2*PI)
    modes = vectors[:order**2, audible]  # unit generalized mass

    # Evidence packs the upright face as (world X, world Z, gauge).
    x, z = np.clip(.5+points[:, [0, 2]]/[width, height], 0., 1.).T
    at_x = legendre.legval(2*x-1, coeff).T
    at_z = z[:, None]*legendre.legval(2*z-1, coeff).T
    at_point = (at_x[:, :, None]*at_z[:, None, :]).reshape(len(points), order**2)
    # Sum in the same order for each event, including single-event prefixes.
    drive = np.einsum("ij,jk->ik", at_point, modes)
    # Rayleigh integral over the face toward the renderer's elevated 1 m
    # microphone. Opposing lobes cancel according to their acoustic phase.
    k = omega/C_AIR
    def aperture_nodes(span):
        return legendre.leggauss(order+1+math.ceil(k.max(initial=0)*span/PI))
    qx, wx = aperture_nodes(width)
    qz, wz = aperture_nodes(height)
    xb = legendre.legval(qx, coeff).T
    zb = (qz[:, None]+1)/2*legendre.legval(qz, coeff).T
    xx, zz = np.meshgrid(qx*width/2, qz*height/2, indexing="ij")
    distance = np.sqrt(1+xx**2+zz**2-2*(xx+zz)/math.sqrt(3)).ravel()
    phase = np.exp(-1j*(distance[:, None]-1)*k)
    surface = (area/4*np.kron(wx, wz)/distance)[:, None]*(np.kron(xb, zb) @ modes)
    # Positive contact pressure pushes into the struck face, away from
    # the microphone in the incident half-space.
    gain = -RHO_AIR*hz*np.sum(surface*phase, axis=0)
    eta = mat.loss_factor_eta*(hz/250.)**mat.eta_freq_exp
    if table is not None:
        # Rotational line impedance at zero junction translation is
        # (1+i)*D*k/omega. Both sides of the bench absorb work at the same
        # angular velocity. Including the evanescent wave at each root
        # gives power transmission 2*R1*R2/(R1+R2)^2.
        bench = _body_material(table)
        h = table.wall_thickness_m or table.dims_m[2]
        d_table = bench.density_kg_m3*h*_plate_scale(bench, h)**2
        k_wall = (areal_mass*omega**2/dz_bend)**.25
        k_table = (table.mass_kg/table.area_m2*omega**2/d_table)**.25
        r_wall, r_table = dz_bend*k_wall, 2*d_table*k_table
        transmission = 2*r_wall*r_table/(r_wall+r_table)**2
        # Diffuse incident flux c_group*E/pi across the bottom edge.
        eta += 2*transmission/(PI*k_wall*height)
    eta_air = (2*PI/AIR_IMPEDANCE)*abs(gain)**2/omega
    eta = eta*damping_scale + eta_air
    gain /= math.sqrt(max(1., np.sum(eta_air/eta)))
    sign = np.where(gain.real < 0, -1., 1.)
    return ModalBank(hz, 2*np.log(1000.)/(omega*eta), np.ones_like(hz),
                     abs(gain.real), drive*sign, ("plate",)*len(hz), eta, gain.imag*sign)

def _rail_resonator(mat, geom, points, table, contact_load, strike_radii, structural_damping_scale: float = 1.0):
    """Coupled Ritz model of a free-edged orthotropic slab on translating rail lines."""
    from numpy.polynomial.legendre import Legendre, leggauss
    from scipy.linalg import block_diag, eigh

    length, width, h = geom.dims_m
    span = geom.rail_spacing_m or length
    swap_xy = (geom.rail_sep_axis == 1) or (geom.rail_spacing_m is not None and span >= length and span < width)
    if swap_xy:
        length, width = width, length
        points = points[:, [1, 0, 2]] if points.shape[1] >= 3 else points[:, [1, 0]]
        geom = replace(
            geom,
            dims_m=(length, width, h),
            fixture_footprint_m=(geom.fixture_footprint_m[1], geom.fixture_footprint_m[0]) if geom.fixture_footprint_m else None,
            fixture_offset_m=(geom.fixture_offset_m[1], geom.fixture_offset_m[0]),
        )
    if span >= length:
        span = min(span, 0.99 * length)
    q, weights = leggauss(24)
    weights = np.outer(weights, weights).ravel()/4
    # The constraints apply only at the two rail lines. Both overhangs
    # and the transverse edges retain free displacement and free slope.
    node_factor = Legendre([-float(span/length)**2]) + Legendre.basis(1)**2
    xb = [node_factor*Legendre.basis(i) for i in range(10)]
    if geom.rail_radius_m:
        # Complete the trial space with finite settlement and rotation at
        # the bearings. The remaining functions vanish on both rail lines.
        xb = [Legendre.basis(0),Legendre.basis(1)] + xb
    yb = [Legendre.basis(i) for i in range(10)]

    def field(dx, dy):
        xx = np.array([p.deriv(dx)(q)*(2/length)**dx for p in xb])
        yy = np.array([p.deriv(dy)(q)*(2/width)**dy for p in yb])
        return np.einsum("ik,jl->klij",xx,yy).reshape(len(weights),-1)

    def gram(a, b):
        return a.T @ (weights[:, None]*b)

    phi, dx, dy, xx, xy, yy = [field(i,j) for i,j in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))]
    axes, shear = _wood_axes(mat)
    et = axes[2]
    modulus = geom.flexural_modulus_pa or mat.youngs_pa
    d11 = modulus*h**3/(12*(1-mat.poisson**2*et))
    cross = gram(xx,yy)
    area = geom.area_m2
    stiffness = area*(d11*(gram(xx,xx)+et*gram(yy,yy)+mat.poisson*et*(cross+cross.T))
                      + modulus*shear[2]*h**3/3*gram(xy,xy))
    mass = geom.mass_kg
    if geom.rail_radius_m:
        # Finite-depth line bearing under gravity preload. The logarithmic
        # compliance is the integral of the plane-strain half-space response
        # from the Hertz half-width to the opposite face of the board.
        radial_modulus = modulus*axes[1]/(1-mat.poisson**2*axes[1])
        preload = mass*9.81/2
        half_width = math.sqrt(4*preload*geom.rail_radius_m/(PI*radial_modulus*width))
        line_k = PI*width*radial_modulus/(2*math.log1p(4*h/half_width))
        ys = np.array([poly(q) for poly in yb])
        _,w_line = leggauss(len(q))
        bearings = []
        rotations = []
        for u_rail in (-span/length,span/length):
            xs = np.array([poly(u_rail) for poly in xb])
            bearing = np.einsum("i,jk->kij",xs,ys).reshape(len(q),-1)
            bearings.append(bearing)
            slope = np.array([poly.deriv()(u_rail)*2/length for poly in xb])
            rotations.append(np.einsum("i,jk->kij",slope,ys).reshape(len(q),-1))
            stiffness += line_k*bearing.T @ (w_line[:,None]/2*bearing)
    inertia = mass*(gram(phi,phi)+h*h/12*((1+1/(5/6*shear[0]))*gram(dx,dx)
                                           +(1+et/(5/6*shear[1]))*gram(dy,dy)))
    # A flat-ended punch loads a disk with p(r) proportional to
    # 1/sqrt(a^2-r^2). Substitution r=a*sqrt(1-z^2) gives uniform dz.
    offsets = np.zeros((1,2))
    fractions = np.ones(1)
    if contact_load and contact_load[0].shape == "solid_cylinder":
        z, wz = leggauss(4)
        r = contact_load[0].dims_m[0]*np.sqrt(1-((1+z)/2)**2)
        angle = np.arange(16)*2*PI/16
        offsets = (r[:,None,None]*np.column_stack((np.cos(angle),np.sin(angle)))).reshape(-1,2)
        fractions = np.repeat(wz/32,16)
    if strike_radii is not None:
        offsets = offsets[None,:,:]*(strike_radii/contact_load[0].dims_m[0])[:,None,None]
    uv = 2*(points[:,None,:2]+offsets)/[length,width]
    inside = np.all(abs(uv)<=1,axis=2)
    fraction = inside*fractions
    # At a plate edge only the overlapping part of the punch loads the slab.
    total = fraction.sum(axis=1,keepdims=True)
    fraction /= np.where(total>0,total,1.)
    uv = np.clip(uv,-1.,1.)
    pickup = np.einsum("ikp,jkp,kp->kij",[p(uv[:,:,0]) for p in xb],
                       [p(uv[:,:,1]) for p in yb],fraction).reshape(len(points),len(xb)*len(yb))
    mean = weights @ phi
    board_count = len(mean)
    bench = _body_material(table) if table else None
    tm = list(_table_modes(bench,replace(table,shape="flat_plate"))) if table else []
    # Symmetric bending coordinates of a separate baseplate. Both
    # rail lines sample its displacement, averaged over their loaded width.
    has_base = bool(geom.fixture_footprint_m and geom.fixture_thickness_m)
    moving_mass = mass + geom.fixture_mass_kg
    translation = mass*mean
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
        at_rail = np.cos(PI*bm*span/(2*lx))*np.sinc(bn*width/(2*ly))
        base_mean = np.sinc(bm/2)*np.sinc(bn/2)
        mb = base_mass/4
        cross = np.outer(translation,at_rail)
        base_inertia = mb*np.eye(len(base_f))+(mass+rail_mass)*np.outer(at_rail,at_rail)
        inertia = np.block([[inertia,cross],[cross.T,base_inertia]])
        stiffness = block_diag(stiffness,np.diag(mb*(2*PI*base_f)**2))
        translation = np.r_[translation,base_mass*base_mean+(mass+rail_mass)*at_rail]
        pickup = np.column_stack((pickup,np.broadcast_to(at_rail,(len(points),len(base_f)))))
    support_count = len(translation)
    if tm:
        m,n,f = np.array(tm).T
        tx,ty,_ = table.dims_m
        bx,by = geom.fixture_offset_m
        lx,ly = geom.fixture_footprint_m or (span,width)
        foot = (np.sin(m*PI*(.5+bx/tx))*np.sin(n*PI*(.5+by/ty))
                *np.sinc(m*lx/(2*tx))*np.sinc(n*ly/(2*ty)))
        mt = table.mass_kg/4
        stiffness = block_diag(stiffness,np.diag(mt*(2*PI*f)**2))
        cross = np.outer(translation,foot)
        inertia = np.block([[inertia,cross],[cross.T,mt*np.eye(len(f))+moving_mass*np.outer(foot,foot)]])
        pickup = np.column_stack((pickup,np.broadcast_to(foot,(len(points),len(foot)))))
    eigenvalues, modes = eigh(stiffness,inertia)
    audible = (eigenvalues > 0) & (eigenvalues <= (2*PI*AUDIO_BAND_HZ)**2)
    f = np.sqrt(eigenvalues[audible])/(2*PI)
    modes = modes[:,audible]
    if not f.size:
        return ModalBank(f,f.copy(),f.copy(),f.copy(),np.empty((len(points),0)),(),f.copy(),f.copy())
    # Mass-normalized coordinates give each native oscillator unit generalized
    # inertia. Reciprocal drive and radiation retain the eigenvector's sign.
    drive = pickup @ modes
    k = 2*PI*f/C_AIR
    # Coherent Rayleigh projection toward a one-metre elevated microphone.
    # Use wavelength-adaptive Gauss-Legendre quadrature so high-frequency
    # modes (k*L >> 24) do not suffer spatial aliasing.
    cos_x,cos_y = 1/math.sqrt(3),-1/math.sqrt(3)
    n_qx = max(24, int(math.ceil(float(k.max())*length/PI))+16)
    n_qy = max(24, int(math.ceil(float(k.max())*width/PI))+16)
    qx_r, wx_r = leggauss(n_qx)
    qy_r, wy_r = leggauss(n_qy)
    w_rad = np.outer(wx_r, wy_r).ravel()/4.0
    xx_r = np.array([p(qx_r) for p in xb])
    yy_r = np.array([p(qy_r) for p in yb])
    phi_rad = np.einsum("ik,jl->klij", xx_r, yy_r).reshape(len(w_rad), -1)
    xq, yq = np.meshgrid(qx_r*length/2, qy_r*width/2, indexing="ij")
    ray = (xq*cos_x+yq*cos_y).ravel()
    distance = np.sqrt(1+xq.ravel()**2+yq.ravel()**2-2*ray)
    phase = np.exp(-1j*(distance[:,None]-1)*k)/distance[:,None]
    volume = np.sum(area*w_rad[:,None]*(phi_rad @ modes[:board_count])*phase,axis=0)

    # Project all exposed faces to the same point. A moving surface below
    # the slab has a different delay, and its hidden area does not radiate.
    def aperture(sx,sy,dx,dy,z,shapes):
        def nodes(span):
            return leggauss(max(16, math.ceil(k.max()*span/PI)+12))
        qx,wx = nodes(sx)
        qy,wy = nodes(sy)
        x,y = np.meshgrid(qx*sx/2+dx,qy*sy/2+dy,indexing="ij")
        x,y = x.ravel(),y.ravel()
        dist = np.sqrt((x-cos_x)**2+(y-cos_y)**2+(z-1/math.sqrt(3))**2)
        measure = sx*sy/4*np.outer(wx,wy).ravel()/dist
        basis = shapes(x,y)*measure[:,None]
        return basis.T @ np.exp(-1j*(dist[:,None]-1)*k)

    uniform_board = area*(w_rad @ phase)
    base_share = np.zeros_like(f)
    table_z = -h
    translated_area = uniform_board
    if has_base:
        base_modes = modes[board_count:support_count]
        base_z = -(h+2*(geom.rail_radius_m or 0.))
        table_z = base_z-gauge
        def base_shapes(x,y):
            flex = np.cos(PI*x[:,None]*bm/lx)*np.cos(PI*y[:,None]*bn/ly)
            return np.column_stack((np.ones(len(x)),flex))
        exposed = (aperture(lx,ly,0.,0.,base_z,base_shapes)
                   -aperture(length,width,0.,0.,base_z,base_shapes))
        translated_area = uniform_board+exposed[0]
        volume += np.sum((exposed[1:]+at_rail[:,None]*uniform_board)*base_modes,axis=0)
        base_share = mb*np.sum(base_modes**2,axis=0)
    bench_share = np.zeros_like(f)
    if tm:
        def table_shapes(x,y):
            return (np.sin(PI*((x[:,None]+bx)/tx+.5)*m)
                    *np.sin(PI*((y[:,None]+by)/ty+.5)*n))
        shadow_x,shadow_y = geom.fixture_footprint_m or (length,width)
        bench_aperture = (aperture(tx,ty,-bx,-by,table_z,table_shapes)
                          -aperture(shadow_x,shadow_y,0.,0.,table_z,table_shapes)
                          +foot[:,None]*translated_area)
        volume += np.sum(bench_aperture*modes[support_count:],axis=0)
        bench_share = np.sum((modes[support_count:]**2)*mt,axis=0)
    gain = RHO_AIR*f*volume
    resistance = 2*PI*abs(gain)**2/AIR_IMPEDANCE
    omega = 2*PI*f
    eta_rad = resistance/omega
    eta_struct = mat.loss_factor_eta*(f/250.)**mat.eta_freq_exp
    # Energy flux into the grounded support. Bending waves travel at
    # 2*sqrt(beta*omega). Integrate their incident normal velocity over
    # directions; divide the energy leakage rate by two for amplitude.
    board_share = np.maximum(0.,1-bench_share-base_share)
    beta = math.sqrt(d11*area/mass)
    z_board = 8*mass/area*beta*et**.25
    if has_base:
        beta_base = _plate_scale(steel,gauge)
        z_base = 8*steel.density_kg_m3*gauge*beta_base
        transmission = 4*z_board*z_base/(z_board+z_base)**2
        if geom.rail_radius_m:
            # Each bearing spring terminates in the base's bending-wave
            # impedance. Only relative velocity at the two rail lines can
            # deliver power through them. A nodal rail dissipates no work.
            z_rail = z_base/2
            resistance_rail = z_rail/(1+(omega*z_rail/line_k)**2)
            rail_speed_sq = sum((w_line/2) @ (bearing @ modes[:board_count])**2
                                for bearing in bearings)
            gamma = resistance_rail*rail_speed_sq/2
            # Rotation of the lower face produces tangential motion even
            # at a normal-displacement node. The sticking contact and steel
            # rail act as a spring in series with a shear-wave termination.
            shear_speed = steel.wave_speed_m_s/math.sqrt(2*(1+steel.poisson))
            z_t = steel.density_kg_m3*shear_speed*PI*geom.rail_radius_m**2
            k_t = line_k*2*(1-mat.poisson)/(2-mat.poisson)
            slip_sq = sum((w_line/2) @ ((h/2)*(slope @ modes[:board_count]))**2
                          for slope in rotations)
            gamma += slip_sq*z_t/(2*(1+(omega*z_t/k_t)**2))
        else:
            gamma = board_share*2*np.sqrt(beta*omega)/(PI*span)*transmission
    else:
        gamma = np.zeros_like(f)
    if tm:
        beta_table = _plate_scale(bench,table.dims_m[2])
        eta_t = _wood_axes(bench)[0][2]
        gamma += bench_share*2*np.sqrt(beta_table*omega)/PI*(1/tx+eta_t**.25/ty)
        if has_base:
            z_table = 8*table.mass_kg/table.area_m2*beta_table*eta_t**.25
            # Work on the bench depends on the net normal velocity applied
            # by the steel footprint. Higher opposing lobes largely cancel.
            gamma += z_table*(base_mean @ base_modes)**2/2
    eta_struct = eta_struct + 2*gamma/omega
    eta = eta_struct * float(structural_damping_scale) + eta_rad
    rt = np.log(1000)/(PI*f*eta)
    labels = tuple("rail_bench" if share>.5 else ("baseplate" if bs>.5 else "rail_plate") for share,bs in zip(bench_share,base_share))
    sign = np.where(gain.real<0,-1.,1.)
    return ModalBank(f,rt,np.ones_like(f),abs(gain.real),drive*sign,labels,eta,gain.imag*sign)
