# Physical models

This file records the formulas compiled by `physics/`. The implementation remains authoritative for discretisation, truncation and branch conditions; each section names the module that owns it.

Unless a section says otherwise, its explicit one-metre distance is the legacy/regression reference used for source-domain power and budget accounting. It is not an intermediate microphone signal. Listener evaluation applies the same source model directly at each true microphone pose: resolved modal surfaces retarget their complex Rayleigh gain, and direct or compact sources use source strength, retarded source-to-microphone \(1/R\) amplitude and \(R/c_0\) propagation delay. Moving geometry solves \(R=\lVert x_s(\tau)-x_r(t)\rVert\), \(\tau=t-R/c_0\): the source is sampled at emission time \(\tau\), and the receiver is sampled at current time \(t\). Negative emission times clamp only the source track. The convergence fallback uses a source-only subsonic speed bound; receiver speed does not enter its bracket or rejection condition. Within each channel, Python serially materializes fixed gains for static microphones and per-sample gain tracks for moving microphones, including all listener/context/cache dependencies. The generic synchronous `sdt_pbr_run_jobs` ABI executes listener and bank work; oneTBB tasks never call Python. The [listener contract](listener.md) owns geometry and preparation, and the [regression baseline](../regression.md#verification-layers) owns current verification.

The [coupled evolution design](coupled_evolution.md) extends these formulas to continuous feedback, unilateral events and conservative splitting. Its candidate methods require independent convergence checks.

## Modal oscillator

A compiled mode is an oscillator with generalized coordinate \(q_m\), modal inertia \(M_m\) and generalized drive \(f_m\),

\[
M_m\ddot q_m+2M_m\gamma_m\dot q_m+M_m(\omega_m^2+\gamma_m^2)q_m=f_m,
\]

where \(\omega_m=2\pi f_m\) and \(\gamma_m=\ln 1000/T_{60,m}\). A bank stores a complex pressure gain \(g_m=g^R_m+jg^I_m\), in Pa/(m/s) for a translational coordinate and with corresponding units for other declared coordinates; `gain_rad` and `quadrature_gain` are its real and imaginary views. A stored gain evaluated at the conventional one-metre receiver is the legacy reference value; the resolved modal surface can instead be retargeted to a true microphone pose. With velocity \(v_m=\dot q_m\) and exact acceleration \(a_m=\ddot q_m\), the renderer forms

\[
p(t)=\sum_m\left(g^R_m v_m(t)+g^I_m\frac{a_m(t)}{\omega_m}\right).
\]

For a free interval the exact solution used by `loaded/receiver_prep.py` is

\[
q(t)=e^{-\gamma t}\left(q_0\cos\omega t+\frac{v_0+\gamma q_0}{\omega}\sin\omega t\right),
\]

with the corresponding velocity derivative. The held/loaded receiver derives both derivatives analytically from the state equation,

\[
a_m(t)=f_m(t)-2\gamma_m v_m(t)-(\omega_m^2+\gamma_m^2)q_m,
\]

and reads \(p=\sum_m(g^R_mv_m+g^I_ma_m/\omega_m)\); the state equation above is divided by \(M_m\) when evaluating acceleration. For spatial rendering, \(g_m\) is the complex gain retargeted to the current true microphone pose, per sample on the moving-listener path. A backward difference of velocity is not an acceleration substitute; its high-frequency amplitude and phase error would enter both pressure channels and the held disk-patch pressure.

## Plates and rails

For a wood-like orthotropic plate the code uses the principal ratios \(a_2=E_T/E_L\), \(a_3=G_{LT}/E_L\) from `_wood_axes`, and the Kirchhoff rigidities

\[
D_{11}=\frac{E_L h^3}{12(1-\nu^2a_2)},\quad
D_{22}=a_2D_{11},\quad
D_{12}=\nu D_{22},\quad
D_{66}=\frac{E_La_3h^3}{12}.
\]

For blocks and graph solids, the compatibility `grain_axis` setting defaults to longest dimension L, middle R and shortest T. It is a material-axis convention, not an inferred texture direction; authors whose grain differs must state that axis. Plates retain their existing first in-plane dimension as L. `_wood_axes` states the three principal moduli in `(L, R, T)` order and the shear moduli as the named planes `(G_LR, G_RT, G_LT)`, with yellow-poplar ratios `(0.075, 0.011, 0.069)`. A plate cut with its grain along its first in-plane dimension spans the L–T plane, so the ratio across the grain is the tangential one: \(a_2=E_T/E_L\), which is 0.043 for the yellow-poplar surrogate, not the radial 0.092. The radial modulus does not enter Kirchhoff bending at all; it states the through-thickness compliance and appears only where a contact presses into an edge, as the rail's Hertz line stiffness does. L–T Kirchhoff twisting uses \(G_{LT}\), transverse displacement along T uses \(G_{LT}\), and transverse displacement along L uses \(G_{LR}\).

For a simply supported rectangular plate the natural frequency is

\[
f_{mn}=\frac{1}{2\pi}\sqrt{\frac{D_{11}k_x^4+2(D_{12}+2D_{66})k_x^2k_y^2+D_{22}k_y^4}{\rho h\,\epsilon_{mn}}},
\]

with \(k_x=m\pi/a\), \(k_y=n\pi/b\), and the open-plate shear correction

\[
\epsilon_{mn}=1+\frac{h^2}{12(5/6)}
\left(\frac{k_x^2}{G_{LT}/E_L}
+\frac{k_y^2(E_T/E_L)}{G_{LR}/E_L}\right).
\]

Clamped panels use \(\phi_{mn}(u,v)=\sin(\pi u)\sin(m\pi u)\sin(\pi v)\sin(n\pi v)\). For \(\phi_m(u)=\sin(\pi u)\sin(m\pi u)\), let \(N_m=\int_0^1\phi_m^2du\), \(S_m=\int_0^1(\phi_m')^2du\) and \(C_m=\int_0^1(\phi_m'')^2du\), with analogous \(N_n,S_n,C_n\). The stiffness and frequency are

\[
K_{mn}=D_{11}C_mN_n+2(D_{12}+2D_{66})S_mS_n+D_{22}C_nN_m,
\qquad
f_{mn}=\frac{1}{2\pi}\sqrt{\frac{K_{mn}}{M N_mN_n}}.
\]

The same trial functions supply the curvature moments, with the twisting coefficient \(D_{12}+2D_{66}\) and the exact \(N_xN_y\) modal-inertia normalization, where \(N_m=3/8\) for \(m=1\) and \(1/4\) otherwise. No separate modal-mass approximation enters the frequency.

A plate that enables rigid-body coordinates may state a rigid mass \(M_r\) independently of its bending stock. The heave coordinate then carries \(M_r\), and each rock carries \(M_r/3\); without the override, the plate's physical mass supplies those values. This changes the supported rigid modes without changing the bending basis.

`graph/scene_rail.py` states the rail family as three graph objects. The slab is a `plate` element with two interior `line` ports; the steel baseplate is a plate whose top lines meet the slab and whose foot lines meet the bench; the bench is the table object with the same lines on its top. The bearing stiffness is the legacy resonator's line spring,

\[
k_l=\frac{\pi w E_r}{2\ln\left(1+4h/a_H\right)},\qquad
a_H=\sqrt{\frac{4PR}{\pi E_rw}},
\]

with \(E_r=E_La_R/(1-\nu^2a_R)\), \(a_R=E_R/E_L\), preload \(P=mg/2\) of the member the line carries, and \(w\) the line length. The formula gives the whole line's total stiffness \(k_l\) in \(\mathrm{N/m}\). A line port and a `line_contact` junction state the stiffness density \(k_l/w\) in \(\mathrm{N/m^2}\); a group binds two line ports with the series of their density values, and the compiler applies the line weight \(w/N\) per sampled channel. Uniform line displacement therefore recovers the total stiffness \(k_l\) exactly once.

The slab's three rigid coordinates are the settlement and rocks the legacy trial space carried as its first Legendre functions; its bending coordinates are the plate element's, and the plate basis's nodal rim is the limit [the scene definitions](scene_definitions.md#rail-supported-plate) record. The impact front travels along L towards the rails, so its Mindlin shear reference uses \(G_{LT}\) alone rather than a geometric mean of unrelated planes; the same contact pulse is rendered once. There is no separate rail aperture or support-loss model: each member radiates through its own plate aperture and adds its own structural loss, and the lines add no damping of their own. Volume velocity is projected to the conventional one-metre reference by

\[
V_m=\int_S \phi_m(\mathbf{x})\,\frac{e^{-ik(r_m(\mathbf{x})-1)}}{r_m(\mathbf{x})}\,dS,
\]

and the one-metre reference modal pressure gain is \(g_m=\tfrac12\rho_0 f_m V_m\), the free-field half of the baffled form. Listener evaluation uses the same surface integral with the microphone's actual distance and propagation phase, never this reference waveform. The radiation resistance follows \(R_{\mathrm{rad},m}=4\pi\overline{|g_m|^2}/Z_0\), with \(\eta_{\mathrm{rad}}=R_{\mathrm{rad}}/\omega\); a thin panel's second side and its environment decide whether the mean is over the full sphere or over a half-space, as [the complex radiation contract](radiation.md) records.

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

The modal inertia is \(M/4\) and the mean-square area of mode \(n\) is \(A_n=LW/(2n+1)\). Its aperture gain \(g_n\) gives \(R_n=4\pi|g_n|^2/Z_0\), and the modal loss is \(\eta_n=\eta+(R_n+c_d)/(2\pi f_nM/4)\).

A clamped plate uses the trial functions and exact curvature moments defined above. Its modal inertia is \(Mn_xn_y\), with \(n_x=3/8\) for \(m=1\) and \(1/4\) otherwise (and the same for \(n_y\)); the mean area is \(1/4\) only for \((1,1)\), because every higher clamped trial function is orthogonal to the piston mode.

Rectangular beams use the Euler–Bernoulli bending scale \(ch/\sqrt{12}\), without the plate's Poisson-ratio correction. Their local coordinate is centered on the member, so the port map and radiating face both evaluate \(u=\operatorname{clip}(1/2+x/L,0,1)\). Modal inertia follows the actual shape integral: clamped bending uses \(M\), simply supported and free bending use \(M/2\), and every axial shape uses \(M/2\).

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

For a thin cylindrical shell of radius \(r\), height \(H\) and wall thickness \(t\), with \(n\) circumferential half-waves, `shell.py` uses the inextensional ring frequency

\[
f_n=\frac{c t}{2\pi r^2\sqrt{12(1-\nu^2)}}\frac{n(n^2-1)}{\sqrt{n^2+1}},
\]

and the Donnell axial family with dimensionless axial wavenumber \(k_a=\pi r/H\). Its axial shape is \(\sin(\pi z/H)\), so shape and frequency share the same \(k_z=\pi/H\):

\[
f_{\mathrm{axial},n}=\sqrt{\left(f_{\mathrm{flex}}(k_a^2+n^2)\right)^2+
\left(\frac{c}{2\pi r}\frac{k_a^2}{k_a^2+n^2}\right)^2}.
\]

A shallow cap replaces the ring term with a meridional membrane estimate and, when resting, adds the indentation and foot stiffnesses in series.

Modal inertia is the physical mass times the shape's mean square over its actual surface measure. The two axisymmetric circular-plate shapes have mean squares \(1/3,1/5\) for simply supported and \(1/5,3/35\) for clamped boundaries. A cylindrical shell's ring and axial families use \(M/2\) and \(M/4\). A cap's uniform breathing mode uses \(M\); its ring and axial modes use the same `cap_lobe` surface integral as the aperture and pickup, including the spherical-cap area measure.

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

The slider and receiver conductances are \(G=Z_0A/Z_p\) with \(Z_p=8\rho hc_f\); the slider share is \(G_s/(1+G_s+G_r)\). In this mechanical mobility partition, “receiver” is the body receiving contact motion, not a microphone. A porous frame replaces the air bulk modulus by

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

The compact dipole pressure at the legacy reference distance `RECEIVER_DISTANCE_M = 1` m is assembled from the two body displaced-volume accelerations \(u_a,u_b\),

\[
p_{\mathrm{dip}}=\frac{\rho_0}{2c_0}\frac{3}{4\pi}(1-\phi_p)^2
\sqrt{\frac{u_a^2+u_b^2}{3}-2u_au_bI(\alpha)},
\]

where \(\phi_p\) is the pore fraction, \(I(\alpha)\) is the centre-to-centre phase integral in `impact/fields.py` and \(\alpha=\pi s/(c_0t_c)\). The integral is evaluated as

\[
I(\alpha)=\frac13e^{-0.3\alpha^2},
\]

which matches the leading quadrupole expansion \(1/3-\alpha^2/10\) as \(\alpha\to0\) and decays to the incoherent limit for large separation. A rolling sphere applies the long-wavelength aperture factor \(1+ka^2/(1+ka^2)\).

The cross term is the coherence: at zero separation the two opposite displaced volumes cancel to \((u_a-u_b)^2/3\), and at large separation nothing interferes. The square root around the whole expression is a broadband pulse average, not a magnitude sum of two sources, because a Hertz contact pulse has no single frequency at which to carry a phase. The contact's other pressure channels are calibrated the same way: the pore puff of independent jets adds in power. For listener output, compact-source strength and source-to-microphone geometry determine \(1/r\) amplitude and \(r/c_0\) delay directly; the fixed one-metre formula is retained only as source-domain reference metadata.

## Volume radiators

A free-field moving area \(A\) with acceleration \(a\) has the legacy reference pressure at receiver distance \(r=\mathrm{RECEIVER\_DISTANCE\_M}=1\) m

\[
p=\frac{\rho_0A}{4\pi r}a.
\]

Compressed pads and porous layers can radiate as volume sources. Sealed air already contributes to the mass and stiffness of the enclosing panels, so the panels radiate that motion once.

A compressed pad radiates from its perimeter with moving area \(A_m=(4/\pi^2)A\,\mathrm{sinc}^2(\xi/2)\) and Poisson bulge \(b=\nu(d/R)/\sqrt{1+(d/R)^2}\), giving \(p/F=\rho_0A_mb/(4\pi m\,\mathrm{RECEIVER\_DISTANCE\_M})\). A porous layer uses the fast and slow pore-jet speeds

\[
c_f=c\sqrt{\frac{2\phi}{1+\phi}},\qquad c_s=c_f\sqrt{1-\phi},
\]

with vent band \(c_s/(2\pi h)\) to \(c_f/(2\pi h)\), vent time \(L/c_s\), and pressure \(\rho_0A/(2\pi m_{\mathrm{frame}}\,\mathrm{RECEIVER\_DISTANCE\_M})\). The early panel-front pressure per unit force carries the same reference-distance denominator, so every compact reference coefficient closes in SI without an implicit metre. Listener pressure instead uses the true microphone distance in the same \(1/r\) geometry; no one-metre coefficient is converted into the listener waveform.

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

Generated strikes at resolved point ports and on fixed supports include recoil through both independent banks. The fixed support has no rigid translation but its modes can still move. An impulse \(J\) excites each initially resting mode by \(J\phi_j/m_j\) in velocity. The same projection \(\phi_j\) returns that motion to the contact. The pulse therefore sees

\[
Y=\sum_{\text{both banks}}\frac{\phi_j^2}{m_j},\qquad
m_{\rm pulse}^{-1}=m_{\rm incident}^{-1}+Y .
\]

The incident mass describes incoming motion under the participating-mass approximation above. In the impulse limit the modes receive kinetic energy \(J^2Y/2\), the outgoing approach speed is \(v-J/m_{\rm incident}\), and contact dissipation is \(Jv-J^2/(2m_{\rm pulse})\). The recoil estimate assumes negligible initial vibration. The independent audit measures actual work as the modes evolve under their stiffness and damping. An isolated collision of two mobile bodies with calibrated participation and no resolved point port retains its participating mass. Contacts in a shared group have their own coupled motion.

For a generated punch on a rail-supported plate, the slab modes contribute to pulse inertia. This accounts for the slab response once, so the contact law omits its modal series compliance. The punch footprint follows indentation during compression while the incident mass still determines incoming work. A subsequent hold couples the punch to the board from its onset. A measured force bypasses the compression solve.

For simultaneous generated strikes on the same pair of independent banks, the incident coordinates remain independent while the modal motion is shared. The compression impulses \(j\) solve the unilateral contact problem

\[
A=\mathrm{diag}(1/m_{\rm incident})+\sum_{\rm banks}\Phi M^{-1}\Phi^T,\qquad
j\ge0,\qquad Aj-v\ge0,\qquad j^T(Aj-v)=0.
\]

Each row of \(\Phi\) projects one contact onto the bank. A point already separating under the other impulses gets no pulse. If only one point remains loaded, its isolated model applies. For multiple loaded points \(m_{{\rm pulse},i}=j_i/v_i\) gives each compression impulse to the scalar contact integrator. In the elastic impulse limit the total impulse vector \(2j\) conserves the combined incident and modal kinetic energy since \(j^TAj=j^Tv\). Finite contact durations and restitution differences are approximated by evolving the pulses independently after this solve.

```mermaid
flowchart LR
    A[Incoming motion] --> C[Compression impulses]
    B[Point projections and modal masses] --> C
    C --> H[Hunt-Crossley pulse]
    B --> D[Surface compliance and duration]
    D --> H
    H --> R[Modal and direct radiation]
    P[Prescribed force or impulse] --> R
    A --> W[Independent work audit]
    R -->|Modal motion| W
```

On a sealed panel, an ideal point impulse makes recoil depend on the shortest represented wavelength. For a generated strike, estimate the largest elastic contact disk by assigning the incident work to local Hertz compression. A square cell with the same second moments as that disk's Hertz pressure distributes the load and measures the reciprocal velocity. The cell remains fixed during the pulse and is clipped to the panel. This approximation neglects patch growth and overestimates the area when substantial work enters bending. Prescribed forces retain their supplied geometry.

Opposed shells bend even below the onset of local yield. Each wall contributes the reciprocal of its curvature stiffness plus its bending impedance times the bare pulse angular frequency. Use the spherical radius for a cap and the hoop radius for a vessel. This local estimate uses the contact duration before series compliance and retains additional compliance from yielding. It approximates the duration of a short pulse without solving the moving shell contact.

At a point on an open vessel the wall or floor can bend throughout loading. As in prescribed contact geometry and shared group banks, the mass-normalized point amplitudes \(\psi_j\) give a bandwidth-dependent series compliance

\[
C=\sum_j\frac{\psi_j^2}{(2\pi f_j)^2+(2\pi/\tau)^2}.
\]

For this flexible contact, two matching conditions approximate the force history. The incident turning-point calculation including series compliance gives the duration. The impulsive point recoil gives the compression impulse. To preserve that duration, the equivalent Hertz oscillator must have the same stiffness per unit mass as the turning-point model because the elastic contact time varies as \((m/k)^{2/5}\) at fixed approach speed. This uses the flexure once to estimate duration. No second series spring acts on the oscillator. Plastic recoil enters restitution at a reciprocal port and leaves the projection unchanged. Prescribed impulses keep their measured value.

## Measured static pre-resolution

A contact's tangent stiffness follows from its static normal load, not the strike impulse. Collision force sets the event pulse; measured sustained-contact evidence sets the junction stiffness. Hertz gives \(k\propto N^{1/3}\), so substituting a collision's average force would materially change the modes.

`MeasuredContactPreload` is required for sustained-contact group compilation. The producer maps Newton manifolds to support ports and integrates instantaneous solved wrenches over complete consecutive control-step windows to obtain average forces in N and moments in N·m. Missing, incomplete or inconsistent evidence is an error. Analytic statics has been removed; there is no authored or automatic fallback that synthesizes preloads from weights.

Internal member-member loads linearize junction stiffness only. External-support reactions alone enter equilibrium residuals against member weights and declared boundary loads. With oriented contact force \(\mathbf F_i\), group-origin contact moment \(\boldsymbol\tau_i\), applied force \(\mathbf F_a\) at \(\mathbf r_a\), and weight \(\mathbf W_b=(0,0,-W_b)\) at \(\mathbf r_b\), the complete three-dimensional residuals are

\[
\mathbf r_F=\sum_i\mathbf F_i-\sum_a\mathbf F_a-\sum_b\mathbf W_b,
\]

\[
\mathbf r_M=\sum_i\left(\boldsymbol\tau_i+\mathbf r_i\times\mathbf F_i\right)
-\sum_a\mathbf r_a\times\mathbf F_a
-\sum_b\mathbf r_b\times\mathbf W_b.
\]

The same `contact − external` sign convention applies to force and moment. These residuals expose an unmodelled external force, incorrect port association, unstable capture window or solver noise. They never rescale or redistribute measured loads. The formal desktop 562 Hz load-removal measurement remains pending.

## Listener scope and status

The spatial listener is omnidirectional and free field. It adds no room reverb, occlusion or absorption. The online sensor's causal `64`-bin Log-Mel algorithm and observation shape are unchanged, `RobotSourceSlot` remains provenance-only and silent, and phase-free statistical sources keep their power-versus-coherence scheduler with required physical anchors. The real desktop 562 Hz load-removal measurement remains pending by user decision. Listener behavior uses fixed-gain static and per-sample moving inputs through the generic native ABI and oneTBB dispatch. The [regression baseline](../regression.md#verification-layers) owns current verification; ordinary canaries use the **current pinned golden** selected by [tests/sensors/pbr_engine/golden.py](../../../../../tests/sensors/pbr_engine/golden.py).

## Measurement normalization

The single-tap measurement script converts samples to a common amplitude convention before computing windows or levels. Floating-point samples keep their amplitudes. Signed PCM is divided by the integer dtype's full-scale magnitude, which also handles SciPy's left-justified 24-bit samples stored in `int32`; unsigned 8-bit PCM is centred at its silent midpoint and divided by 128. Unsupported sample kinds are rejected rather than silently interpreted. The normalization makes PCM and equivalent floating-point captures produce the same measurement schema and values.
