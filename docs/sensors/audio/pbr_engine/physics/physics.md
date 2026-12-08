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

For a wood-like orthotropic plate the code uses the principal ratios \(a_2=E_R/E_L\), \(a_3=G_{LT}/E_L\) from `_wood_axes`, and the Kirchhoff rigidities

\[
D_{11}=\frac{E_L h^3}{12(1-\nu^2a_2)},\quad
D_{22}=a_2D_{11},\quad
D_{12}=\nu D_{22},\quad
D_{66}=\frac{E_La_3h^3}{12}.
\]

For a simply supported rectangular plate the natural frequency is

\[
f_{mn}=\frac{1}{2\pi}\sqrt{\frac{D_{11}k_x^4+2(D_{12}+2D_{66})k_x^2k_y^2+D_{22}k_y^4}{\rho h\left(1+\epsilon_{mn}\right)}},
\]

with \(k_x=m\pi/a\), \(k_y=n\pi/b\), and the shear correction \(\epsilon_{mn}\) used for open plates in `_plate_f`. Clamped panels replace the sine products with clamped trial functions and evaluate the corresponding curvature moments.

`modal/rail_model.py` uses a two-dimensional Ritz expansion \(\phi(x,y)\) with Legendre trial functions. Its stiffness and mass are

\[
K=A\left[D_{11}G_{xx,xx}+a_2D_{11}G_{yy,yy}+\nu a_2D_{11}(G_{xx,yy}+G_{yy,xx})+\frac{E_La_3h^3}{3}G_{xy,xy}\right],
\]

\[
M=m\left[G_{\phi\phi}+\frac{h^2}{12}\left(\left(1+\frac{1}{(5/6)a_1}\right)G_{xx}+\left(1+\frac{a_2}{(5/6)a_3}\right)G_{yy}\right)\right],
\]

where \(G_{uv}=\int \partial u\,\partial v\,dA\) is the weighted Gram matrix and \(a_1,a_3\) are the shear ratios. The rail bearings add a line spring,

\[
k_l=\frac{\pi w E_r}{2\ln\left(1+4h/a_H\right)},\qquad
a_H=\sqrt{\frac{4PR}{\pi E_rw}},
\]

with \(E_r=E_La_2/(1-\nu^2a_2)\), preload \(P=mg/2\), and the bearing shape functions sampled at the two rail lines. The coupled eigenproblem is

\[
K\phi=\omega^2M\phi,
\]

truncated to \(0<f\le 20\) kHz. Volume velocity is projected to the one-metre microphone by

\[
V_m=\int_S \phi_m(\mathbf{x})\,\frac{e^{-ik(r_m(\mathbf{x})-1)}}{r_m(\mathbf{x})}\,dS,
\]

and the modal pressure gain is \(g_m=\rho_0 f_m V_m\). The radiation resistance follows \(R_{\mathrm{rad},m}=2\pi|g_m|^2/Z_0\), with \(\eta_{\mathrm{rad}}=R_{\mathrm{rad}}/\omega\).

The rail support loss integrates bending-wave leakage at the bearings and the bench,

\[
\eta_{\mathrm{support}}=\frac{2\gamma}{\omega},
\qquad
T_{60}=\frac{\ln 1000}{\pi f\eta},
\]

where the leakage rate \(\gamma\) is assembled from the baseplate and table bending-wave impedances in `rail_radiation._rail_damp`.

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

where \(a_i\) is the modulus ratio on the propagation axis and \(a_s\) the relevant shear ratio. Axial and torsional families use \(c\sqrt{a_i}/(2L)\) and \(c\sqrt{a_s}/(2L)\). The finite-size Weyl tail fills the unresolved high-frequency mobility with a line–surface–bulk mode count.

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

where \(\phi_p\) is the pore fraction, \(I(\alpha)\) is the centre-to-centre phase integral in `impact/fields.py` and \(\alpha=\pi s/(c_0t_c)\). A rolling sphere applies the long-wavelength aperture factor \(1+ka^2/(1+ka^2)\).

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
