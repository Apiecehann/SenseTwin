# Physical models

This file records the formulas compiled by `physics/`. The implementation remains authoritative for discretisation, truncation and branch conditions; each section names the module that owns it.

## Modal oscillator

A compiled mode is a unit-mass oscillator with displacement \(q_m\),

\[
\ddot q_m+2\gamma_m\dot q_m+(\omega_m^2+\gamma_m^2)q_m=f_m,
\]

where \(\omega_m=2\pi f_m\) and \(\gamma_m=\ln 1000/T_{60,m}\). The bank stores the one-metre pressure gain \(g_m\) in Pa/(m/s) and an optional quadrature gain \(q^Q_m\); the renderer forms

\[
p(t)=\sum_m\left(g_m q_m(t)-q^Q_m\dot q_m(t)\right).
\]

For a free interval the exact solution used by `loaded/receiver_prep.py` is

\[
q(t)=e^{-\gamma t}\left(q_0\cos\omega t+\frac{v_0+\gamma q_0}{\omega}\sin\omega t\right),
\]

with the corresponding velocity derivative. The held-receiver path evaluates the modal acceleration \(a(t)=\ddot q(t)\) and reads

\[
p(t)=\sum_m\left(\frac{g_m}{\omega_m}a_m(t)-q^Q_m v_m(t)\right),
\]

which is the discrete readout in `_sample_segment`.

## Plates and rails

For a wood-like orthotropic plate the code uses the principal ratios \(a_2=E_T/E_L\), \(a_3=G_{LT}/E_L\) from `_wood_axes`, and the Kirchhoff rigidities

\[
D_{11}=\frac{E_L h^3}{12(1-\nu^2a_2)},\quad
D_{22}=a_2D_{11},\quad
D_{12}=\nu D_{22},\quad
D_{66}=\frac{E_La_3h^3}{12}.
\]

`_wood_axes` states the three principal moduli in `(L, R, T)` order and the shear moduli as the named planes `(G_LR, G_RT, G_LT)`, with yellow-poplar ratios `(0.075, 0.011, 0.069)`. A plate cut with its grain along its first in-plane dimension spans the L–T plane, so the ratio across the grain is the tangential one: \(a_2=E_T/E_L\), which is 0.043 for the yellow-poplar surrogate, not the radial 0.092. The radial modulus does not enter Kirchhoff bending at all; it states the through-thickness compliance and appears only where a contact presses into an edge, as the rail's Hertz line stiffness does. L–T Kirchhoff twisting uses \(G_{LT}\), transverse displacement along T uses \(G_{LT}\), and transverse displacement along L uses \(G_{LR}\).

For a simply supported rectangular plate the natural frequency is

\[
f_{mn}=\frac{1}{2\pi}\sqrt{\frac{D_{11}k_x^4+2(D_{12}+2D_{66})k_x^2k_y^2+D_{22}k_y^4}{\rho h\left(1+\epsilon_{mn}\right)}},
\]

with \(k_x=m\pi/a\), \(k_y=n\pi/b\), and the open-plate shear correction

\[
\epsilon_{mn}=1+\frac{h^2}{12(5/6)}
\left(\frac{k_x^2}{G_{LT}/E_L}
+\frac{k_y^2(E_T/E_L)}{G_{LR}/E_L}\right).
\]

Clamped panels replace the sine products with clamped trial functions and evaluate the corresponding curvature moments.

A plate that enables rigid-body coordinates may state a rigid mass \(M_r\) independently of its bending stock. The heave coordinate then carries \(M_r\), and each rock carries \(M_r/3\); without the override, the plate's physical mass supplies those values. This changes the supported rigid modes without changing the bending basis.

`graph/scene_rail.py` states the rail family as three graph objects. The slab is a `plate` element with two interior `line` ports; the steel baseplate is a plate whose top lines meet the slab and whose foot lines meet the bench; the bench is the table object with the same lines on its top. The bearing stiffness is the legacy resonator's line spring,

\[
k_l=\frac{\pi w E_r}{2\ln\left(1+4h/a_H\right)},\qquad
a_H=\sqrt{\frac{4PR}{\pi E_rw}},
\]

with \(E_r=E_La_R/(1-\nu^2a_R)\), \(a_R=E_R/E_L\), preload \(P=mg/2\) of the member the line carries, and \(w\) the line length. The scene states \(k_l\) on the line port; a group binds two line ports with a `line_contact` junction, whose stiffness is the series of the two faces' and whose energy is \(k_l\,\Delta G\Delta^T\) with the line weight \(w/N\) per sampled channel.

The slab's three rigid coordinates are the settlement and rocks the legacy trial space carried as its first Legendre functions; its bending coordinates are the plate element's, and the plate basis's nodal rim is the limit [the scene definitions](scene_definitions.md#rail-supported-plate) record. The impact front travels along L towards the rails, so its Mindlin shear reference uses \(G_{LT}\) alone rather than a geometric mean of unrelated planes; the same contact pulse is rendered once. There is no separate rail aperture or support-loss model: each member radiates through its own plate aperture and adds its own structural loss, and the lines add no damping of their own. Volume velocity is projected to the one-metre microphone by

\[
V_m=\int_S \phi_m(\mathbf{x})\,\frac{e^{-ik(r_m(\mathbf{x})-1)}}{r_m(\mathbf{x})}\,dS,
\]

and the modal pressure gain is \(g_m=\tfrac12\rho_0 f_m V_m\), the free-field half of the baffled form. The radiation resistance follows \(R_{\mathrm{rad},m}=4\pi\overline{|g_m|^2}/Z_0\), with \(\eta_{\mathrm{rad}}=R_{\mathrm{rad}}/\omega\); a thin panel's second side and its environment decide whether the mean is over the full sphere or over a half-space, as [the complex radiation contract](radiation.md) records.

## Three-dimensional box frame

The opt-in `frame3d` element is a rectangular cage of twelve axis-aligned rails. The rigid form keeps six generalized coordinates, three translations and three rotations, with the rails' consistent mass and zero own stiffness. The elastic form shares six coordinates — three translations and three rotations — at each of eight corners, giving 48 DOFs after the twelve member matrices are assembled.

One consistent Hermite element represents each rail's axial field, its two cubic bending fields and its linear torsion field. For rail length \(L\), section area \(A\), bending inertia \(I\), density \(\rho\) and Young's modulus \(E\), the two reduced bending references in either plane are

\[
f_{\mathrm{bend},j}=\frac{\sqrt{\lambda_j}}{2\pi L^2}\sqrt{\frac{EI}{\rho A}},
\qquad \lambda_j\in\{720,8400\}.
\]

The linear axial and torsional fields give the reduced references

\[
f_{\mathrm{axial}}=\frac{\sqrt{12}}{2\pi L}\sqrt{\frac{E}{\rho}},
\qquad
f_{\mathrm{torsion}}=\frac{\sqrt{12}}{2\pi L}\sqrt{\frac{G}{\rho}}.
\]

These are the eigenvalues of the chosen consistent Ritz element, not the continuum-exact beam roots. Increasing the rail's mode fidelity requires a richer member basis rather than reinterpreting these references as exact solutions.

For a rectangular section with \(a\ge b\), the Saint-Venant torsion constant is the convergent odd series

\[
J=\frac{ab^3}{3}\left[1-\frac{192}{\pi^5}
\sum_{k=0}^{\infty}
\frac{\tanh\left((2k+1)\pi b/(2a)\right)}{(2k+1)^5}\right].
\]

The rail stiffness uses \(GJ/L\), and its consistent torsional mass uses the same reduced section inertia. The complete elastic-frame damping matrix is

\[
C=\beta K,\qquad \beta=\frac{\eta}{2\pi(250\ \mathrm{Hz})},
\]

so coupled rail coordinates retain their full damping coupling through constraint reduction and modal projection.

### Plate boundary condensation

Each named elastic-frame edge appends six plate coordinates: endpoint displacement, endpoint displacement slope and endpoint twist at each end. The displacement values and slopes use cubic Hermite endpoint functions; twist uses linear endpoint functions. Channel-dependent across-normal interior bubbles enrich the lifts for independent multi-edge fields. They are fixed polynomial multiples of \(n^2(1-n)^2\), with \(n\) measured inward from the edge and double endpoint zeros rather than tuned physics coefficients. Port samples therefore retain the exact Hermite displacement and linear twist traces while the condensed four-edge mass has full rank. The base displacement settlement is a smoothstep across the plate and the base twist is linear across that direction, with the channel-dependent bubbles added to both.

For boundary lift \(b\) and interior Kirchhoff coordinates \(i\), static condensation gives

\[
q_i^*=-K_{ii}^{-1}K_{ib}q_b,\qquad
K_{bb}^{*}=K_{bb}-K_{bi}K_{ii}^{-1}K_{ib}.
\]

The mass coupling uses the static correction plus the lift's inertia cross-term, while ports and radiation use only the physical displacement field. There is no separately tuned plate twist-stiffness coefficient: any plate-side boundary stiffness is the Schur-complement result of the enriched Kirchhoff energy, and the joined rail's Saint-Venant torsion supplies the physical torsional stiffness of the cage. The three `frame_line` channels remain \([w,dw/ds,\theta_{\mathrm{axis}}]\); no membrane-transfer coordinate is introduced.

## Cantilever and clamped plates

`cantilever_bank` refers the clamped-free Euler–Bernoulli modes to tip velocity. The roots solve

\[
\cos\beta_n\cosh\beta_n=-1,
\]

and the natural frequencies are

\[
f_n=\frac{\beta_n^2 c h}{2\pi\sqrt{12}L^2}.
\]

The modal mass is \(M/4\), the mean-square area of mode \(n\) is \(A_n=LW/(2n+1)\), and the radiation resistance is \(R_n=Z_0A_n\kappa_n^2/(1+\kappa_n^2)\) with \(\kappa_n=2\pi f_n\sqrt{A_n/\pi}/c_0\). The modal loss is \(\eta_n=\eta+(R_n+c_d)/(2\pi f_nM/4)\).

A clamped plate uses \(\sin(\pi u)\sin(m\pi u)\sin(\pi v)\sin(n\pi v)\). Its modal mass is \(Mn_xn_y\), with \(n_x=3/8\) for \(m=1\) and \(1/4\) otherwise (and the same for \(n_y\)); the mean area is \(1/4\) only for \((1,1)\), because every higher clamped trial function is orthogonal to the piston mode. `_plate_f` evaluates the frequency from the curvature moments of the same trial functions.

## Work partition

`plate_work_fraction` splits interface power between a plate and a parallel contact dashpot. With \(c_f\) above, the plate driving-point impedance is

\[
Z_p=8\rho h c_f,
\qquad
\beta_p=\frac{Z_p}{Z_p+\max(0,k_d)}.
\]

The same impedance appears in `_slide_plate_efficiency`, where each receiver mode contributes \(4Z_{\mathrm{air},mn}Z_p/(Z_{\mathrm{air},mn}+Z_p)^2\) before the patch filter is applied.

`_participating_mass` bounds the mass that follows a local contact: a closed box uses the modal mass of the struck panel's first bending mode, a porous mat uses \(\rho\) times the loaded footprint and thickness, and a shell uses half its mass.

## Sealed cavity and loaded cushion

`_sealed_lid_modes` is the independent two-coordinate Rayleigh–Ritz oracle for a flexible lid over a sealed cavity: lid displacement and an air displacement that is linear in \(z\) plus a sine term. With lid area \(A\), height \(H\), air mass \(m_a=\rho_0AH\), lid modal mass \(M_\ell\), and the lid's piston area fraction \(\alpha\), the mass and stiffness matrices are

\[
M=\begin{bmatrix}m_a\alpha^2/3+M_\ell & m_a\alpha/\pi\\ m_a\alpha/\pi & m_a/2\end{bmatrix},
\qquad
K=\begin{bmatrix}k_\ell+\rho_0c_0^2A\alpha^2/H & 0\\0& \rho_0c_0^2A\pi^2/(2H)\end{bmatrix},
\]

and the coupled frequencies are the eigenvalues of \(K\phi=\omega^2M\phi\).

`_loaded_cushion_modes` adds the normal compliances of the mat and the loaded body in series,

\[
C=\frac{h(1-\nu^2)}{E^*}+\frac{d(1-\nu^2)}{E^*_{\mathrm{load}}},
\]

with areal mass \(m''=m/A+\rho h/3\). The first three axisymmetric lateral lobes of a freely draining circular patch have roots \(0,3.8317,7.0156\), so

\[
f_j=\frac{1}{2\pi}\sqrt{\frac{1/C+G h\,\beta_j^2/(3R^2)}{m''}},
\]

where \(G\) is the mat shear modulus and \(R=\sqrt{A/\pi}\).

## Shells

For a thin cylindrical shell with \(n\) circumferential half-waves, `shell.py` uses the inextensional ring frequency

\[
f_n=\frac{c h}{2\pi r^2\sqrt{12(1-\nu^2)}}\frac{n(n^2-1)}{\sqrt{n^2+1}},
\]

and the Donnell axial family with dimensionless axial wavenumber \(k_a=\pi r/(2h)\),

\[
f_{\mathrm{axial},n}=\sqrt{\left(f_{\mathrm{flex}}(k_a^2+n^2)\right)^2+
\left(\frac{c}{2\pi r}\frac{k_a^2}{k_a^2+n^2}\right)^2}.
\]

A shallow cap replaces the ring term with a meridional membrane estimate and, when resting, adds the indentation and foot stiffnesses in series.

## Solid bodies

Block bending modes use the free–free roots \(\beta_n=(n+\tfrac12)\pi\) and the Rayleigh correction

\[
f_{n}=\frac{\beta_n^2 r_g c}{2\pi L^2}\sqrt{\frac{a_i}{1+(\beta_n r_g/L)^2\left(1+\frac{a_i}{(5/6)a_s}\right)}},
\qquad r_g=\frac{L_j}{\sqrt{12}},
\]

where \(a_i\) is the modulus ratio on the propagation axis and \(a_s=G_{ij}/E_L\) is the shear ratio in the plane containing the propagation axis \(i\) and transverse displacement axis \(j\). A torsional family about axis \(i\) uses the other two principal axes for its shear plane: torsion about L, R and T uses \(G_{RT}\), \(G_{LT}\) and \(G_{LR}\), respectively. Axial and torsional families use \(c\sqrt{a_i}/(2L)\) and \(c\sqrt{a_s}/(2L)\). The finite-size Weyl tail fills the unresolved high-frequency mobility with a line–surface–bulk mode count.

## Slide plan

A sliding pair uses the isotropic contact modulus \(E^*\), the impedance \(Z=\sqrt{E^*\sqrt{\rho_a\rho_b}}\), and the acoustic coupling \(\ell=4Z_0Z/(Z_0+Z)^2\). The Hertz patch is

\[
a=\left(\frac{3FR}{4E^*}\right)^{1/3},
\qquad
F=\max(F_{\mathrm{preload}},mg),
\]

and the renewal corner is \(v_s=\sqrt{gL}\), \(f_c=\min(8500, v_s/(2\pi\sqrt{r^2+(2a)^2}))\), with \(r\) the combined roughness. The summit slope is \(r/\sqrt{a^2+r^2}\).

The slider and receiver conductances are \(G=Z_0A/Z_p\) with \(Z_p=8\rho hc_f\); the slider share is \(G_s/(1+G_s+G_r)\). A porous frame replaces the air bulk modulus by

\[
K_p=\left[\frac{\phi}{\rho_0c_0^2}+\frac{(1-\phi)3(1-2\nu)}{E}\right]^{-1},
\qquad
c_p=\sqrt{\frac{K_p}{\rho}},
\]

and caps the corner at \(c_p/(2\pi\sqrt{4ra})\). A smooth contact dashpot adds \(f_d=k_t/(2\pi k_d)\) with \(k_t=(6E^{*2}r_cF)^{1/3}\), where \(r_c\) is the contact radius, combined as \(1/\sqrt{1/f_c^2+1/f_d^2}\).

## Impact and plastic flow

The contact compiler supplies the Hertz coefficient \(k_H=\frac43E^*\sqrt{R}\), the Hunt–Crossley coefficient \(b\), and the elastic contact time \(t_c\). The native pulse integrates a Hunt–Crossley law whose rebound restitution satisfies the relation in [the core contact note](../core/physics.md). The turning-point indentation for a purely elastic event is

\[
\delta_{\max}=\left(\frac{1.25\,m v^2}{k_H}\right)^{2/5},
\qquad
F_{\max}=k_H\delta_{\max}^{3/2}.
\]

Series surface or shell compliance adds the energy term \(\tfrac12 C(k_H\delta^{3/2})^2\) and is solved by a monotone root finder. Above the indentation hardness \(H\), the plastic patch radius is \(a=\sqrt{F_{\max}/(\pi H)}\), the extra travel is \(a^2(H_{\mathrm{mean}}/H-1)/R\), and the restitution is scaled by \((H/H_{\mathrm{mean}})^{5/8}\).

The compact dipole pressure at one metre is assembled from the two body displaced-volume accelerations \(u_a,u_b\),

\[
p_{\mathrm{dip}}=\frac{\rho_0}{2c_0}\frac{3}{4\pi}(1-\phi_p)^2
\sqrt{\frac{u_a^2+u_b^2}{3}-2u_au_bI(\alpha)},
\]

where \(\phi_p\) is the pore fraction, \(I(\alpha)\) is the centre-to-centre phase integral in `impact/fields.py` and \(\alpha=\pi s/(c_0t_c)\). The integral is evaluated as

\[
I(\alpha)=\frac13e^{-0.3\alpha^2},
\]

which matches the leading quadrupole expansion \(1/3-\alpha^2/10\) as \(\alpha\to0\) and decays to the incoherent limit for large separation. A rolling sphere applies the long-wavelength aperture factor \(1+ka^2/(1+ka^2)\).

The cross term is the coherence: at zero separation the two opposite displaced volumes cancel to \((u_a-u_b)^2/3\), and at large separation nothing interferes. The square root around the whole expression is a broadband pulse average, not a magnitude sum of two sources, because a Hertz contact pulse has no single frequency at which to carry a phase. The contact's other pressure channels are calibrated the same way: the pore puff of independent jets adds in power.

## Volume radiators

A free-field moving area \(A\) with acceleration \(a\) radiates

\[
p=\frac{\rho_0A}{4\pi}a.
\]

`impact/volume.py` builds two sources, a compressed pad and a porous layer. A sealed cavity is not a third: the air moves with the panels that enclose it, those panels already carry its motion in their modal mass and stiffness, and the plan bounds what the closed surface may emit by the strike's work. A second volume source for the air emitted the panels' own motion twice.

A compressed pad radiates from its perimeter with moving area \(A_m=(4/\pi^2)A\,\mathrm{sinc}^2(\xi/2)\) and Poisson bulge \(b=\nu(d/R)/\sqrt{1+(d/R)^2}\), giving \(p/F=\rho_0A_mb/(4\pi m)\). A porous layer uses the fast and slow pore-jet speeds

\[
c_f=c\sqrt{\frac{2\phi}{1+\phi}},\qquad c_s=c_f\sqrt{1-\phi},
\]

with vent band \(c_s/(2\pi h)\) to \(c_f/(2\pi h)\), vent time \(L/c_s\), and pressure \(\rho_0A/(2\pi m_{\mathrm{frame}})\).

## Held receiver

The held contact adds a rank-one spring and damper between the board pickup port and the punch coordinate. With \(r=[\text{port},-1/\sqrt{m_p}]\) and normal load \(F_N\),

\[
k_t=\left[\frac{1}{1.5(k_H^2F_N)^{1/3}}+C_c\right]^{-1},
\qquad
z_t=\sqrt{k_tm_p},
\]

\[
K\leftarrow K+k_t\,rr^T,\qquad
C\leftarrow C+b_HF_N\,rr^T,\qquad
C_{pp}\leftarrow C_{pp}+\frac{z_t}{m_p}.
\]

The state step uses the matrix exponential of the coupled first-order system; free intervals use the analytical solution above. Engaged punch footprints accumulate the retarded disk pressure

\[
p_{\mathrm{patch}}(t)=\rho_0\frac{r_e^2}{2}\left(a_{\mathrm{tip}}(t)-a_{\mathrm{board}}(t)\right),
\]

which is convolved with the disk-delay kernel in `kernels.py`.

## Surface compliance

For a shallow cap `impact/fields.py` uses the curvature radius \(R_c=(r^2+h^2)/(2h)\), bending rigidity \(D=Eh^3/(12(1-\nu^2))\), cap spring \(k_c=8\sqrt{DEh}/R_c\), and driving-point impedance \(Z_c=8\sqrt{D\rho h}\). The short-pulse compliance is

\[
C=\frac{1}{k_c+2\pi Z_c/\tau}
\]

when the pulse is resolved, otherwise \(C=1/k_c\).

A closed box adds no flexure model of its own: its contact point sits on a plate element of its scene, so the compiled bank's event drive is the mass-normalized amplitude \(\psi_j\) of every mode at that point and the series compliance is the bank itself,

\[
C=\sum_j\frac{\psi_j^2}{(2\pi f_j)^2+(2\pi/\tau)^2}.
\]

The modes are the assembled ones, so the panels' coupling through the cavity is included rather than assumed. The same rule holds for any body whose scene states the contact as a plate point port; a body whose scene states none falls back to the local model above, or to no series compliance when it has no local model either. This compliance is added in series with the Hertz contact in the impact compiler.

## Static pre-solve

A contact's tangent stiffness follows from the load it carries, and that load is not the collision. The two force histories are separate inputs:

| | Collision force | Static load |
|---|---|---|
| Source | impulse divided by duration | stable pre-impact contact measurement, or the balance of weights and declared loads when no measurement is supplied |
| Duration | a few milliseconds | the whole sustained contact |
| Used for | the contact law and the pulse shape of the strike | the linearized stiffness of the sustained contact, and therefore the modes |
| Magnitude | tens of times the weight | the supported load |

Hertz gives \(k\propto N^{1/3}\), so substituting a collision's average force for the static load would raise the stiffness severalfold and the modes with them, by more than 60 percent. Static pre-resolution therefore never reads an impulse.

When `MeasuredContactPreload` is supplied, the audio adapter has already mapped Newton contact manifolds onto the scene's support ports. Group statics uses those loads directly, requires complete coverage of the group's load-carrying contacts, and never fills a missing entry analytically. The measured normal plane and tangential resultant are compared with the free-body demand:

\[
r_N=\sum_i N_i-W,\qquad
r_{M_x}=\sum_i N_i(y_i-c_y),\qquad
r_{M_y}=-\sum_i N_i(x_i-c_x),
\]

\[
\mathbf r_T=\sum_i\mathbf F_{t,i}-\mathbf F_{T,\mathrm{declared}}.
\]

These residuals are reported as diagnostics. They can expose an unmodelled external force, an incorrect port association, an unstable capture window or solver noise, but they do not rescale or redistribute the measured loads.

When no measurement is supplied, the normal loads come from one rigid settling plane over the contact points. With \(w\) the heave and \(\theta_x,\theta_y\) the two tilts, and with \((c_x,c_y)\) the point the resultant load acts through,

\[
N_i = w + \theta_x (y_i-c_y) - \theta_y (x_i-c_x),
\]

and the three equations \(\sum_i N_i = W\), \(\sum_i N_i (y_i-c_y) = 0\) and \(\sum_i N_i (x_i-c_x) = 0\) fix the three unknowns. One contact point, a symmetric set and an eccentric load all follow from the same three equations: the first gives \(N=W\), the second \(N_i=W/n\), and the third puts more load on the corner nearer the resultant.

The analytic fallback solves the force/moment system directly by least squares and checks its residual with load-scaled force and moment limits. A demand that the contacts cannot balance is rejected instead of being returned as a plausible pre-load. A contact the solve would have to pull is removed and the remaining set is solved again, repeatedly if necessary; contacts left at zero are reported as not supporting. Near-zero active loads are clamped before the final active-set solve, so moving the resultant by one floating-point ulp past a support edge leaves the active preloads unchanged. Tangential load is compared with \(\mu W\) once: a group whose horizontal load outruns its friction budget is reported as sliding, and its contacts are not linearized as static friction.

The formal desktop 562 Hz load-removal measurement remains pending and is explicitly skipped by this change.

## Measurement normalization

The single-tap measurement script converts samples to a common amplitude convention before computing windows or levels. Floating-point samples keep their amplitudes. Signed PCM is divided by the integer dtype's full-scale magnitude, which also handles SciPy's left-justified 24-bit samples stored in `int32`; unsigned 8-bit PCM is centred at its silent midpoint and divided by 128. Unsupported sample kinds are rejected rather than silently interpreted. The normalization makes PCM and equivalent floating-point captures produce the same measurement schema and values.


