# Rendering physics

This file records the formulas used by `render/` when it turns compiled plans and observations into pressure. The renderer is a synthesis layer: it does not re-derive contact laws, but it does apply radiation, gating and reduced-mass transfer. Code is authoritative for every discrete filter and branch.

## Modal pressure

For a compiled bank the pressure is the modal superposition

\[
p[n]=\sum_m\left(g_m q_m[n]-q^Q_m v_m[n]\right),
\]

where \(q_m\) is modal displacement, \(v_m\) modal velocity and \(g_m\) the one-metre gain. Rigid impacts add the native Hertz/Hunt–Crossley pulse and the early panel-front terms from `physics/impact`; joint mechanisms add local rubbing and panel radiation.

## Spring latch

A moving piston face of area \(A\) radiates as a compact baffled source,

\[
p(t)=\frac{\rho_0 A}{2\pi r}a(t),
\]

with \(r=1\) m in the engine. The face acceleration is obtained from the observed travel speed through a first-order mechanical dashpot with resistance \(R=\sqrt{mk}+c_d\),

\[
a[n]=\alpha a[n-1]+(1-\alpha)f_s\left(v[n]-v[n-1]\right),
\qquad
\alpha=e^{-R/(mf_s)}.
\]

The lid-bearing rotation is converted to tangential speed \(v_t=r_b\dot\theta\) and rendered with the compliant-rubbing kernel.

## LuGre friction

The joint LuGre kernel carries a bristle state \(z\) per mode. Its friction force is

\[
F=\sigma_0z+\sigma_1\dot z+\sigma_2v,
\qquad
\dot z=v-\sigma_0\frac{|v|}{g(v)}z,
\]

with the Stribeck curve \(g(v)=F_c+(F_s-F_c)e^{-(v/v_s)^2}\). The load channel is first modulated by the roughness preload

\[
F_N[n]=F_{N,0}[n]\max\left(0,1+\sqrt{\frac{s}{r}}\,\tilde r[n]\right),
\]

where \(s=\sqrt{r\,r_q}\) is the summit spacing, \(r_q\) the surface roughness and \(\tilde r\) the band-limited patch excitation. For a cork seal the roughness is divided by \(\sqrt{2\pi r_n/s}\) because independent cells add in variance around the neck.

## Cork pop

The released air column is a Helmholtz resonator with

\[
f_0=\frac{c_0}{2\pi}\sqrt{\frac{A}{L V}},
\qquad
A=\pi r_n^2,\quad L=L_n+1.7r_n.
\]

The pressure pulse is a decaying sinusoid \(e^{-\lambda t}\sin(2\pi f_0t)\) with

\[
\lambda=\pi f_0\left(\frac{ka^2}{2}+\frac{\sqrt{1.5\times10^{-5}/(\pi f_0)}}{r_n}+\frac{v_{\mathrm{jet}}}{c_0}\right),
\]

where \(ka=2\pi f_0r_n/c_0\) and \(v_{\mathrm{jet}}=\sqrt{2E_{\mathrm{air}}/(\rho_0AL)}\). The pulse amplitude is normalised by

\[
N=\frac{(2\pi f_0)^2}{4\lambda\left(\lambda^2+(2\pi f_0)^2\right)},
\]

and the initial compression front is transmitted with the area-change coefficient \(4\sigma/(1+\sigma)^2\), \(\sigma=A/A_{\mathrm{cavity}}\).

## Seated parts

At a seated stop the opposite impulse transfers only the reduced-mass share

\[
T=\frac{4mM}{(m+M)^2}
\]

into the housing, with the remainder retained by the moving part. The same factor is used for mortise stops, spring-latch seats and interference plugs. A moving piston face in a baffle is averaged over its retarded wave and its acoustic work is subtracted before the residual is handed to the flexural modes.

## Panel radiation

For a rectangular face of dimensions \(L,W,h\) at frequency \(f\), the mean-square mode area is \(A=LW/4\), the acoustic wavenumber area is

\[
ka^2=\left(\frac{2\pi f}{c_0}\right)^2\frac{A}{\pi},
\]

and the radiation resistance is \(R_{\mathrm{rad}}=Z_0A\,ka^2/(1+ka^2)\). With modal mass \(m_m=\min(M,\rho LWh)/4\) and internal loss \(R_{\mathrm{int}}=2\pi f m_m\eta(f)\), the radiated share is

\[
\beta=\frac{R_{\mathrm{rad}}}{R_{\mathrm{rad}}+R_{\mathrm{int}}}.
\]

This is `physics/slide/fields.panel_radiation`, used by the joint stop and panel paths.

## Contact geometry inference

When an observation omits dimensions, `render/geometry_parts.py` infers volume from mass and material density:

\[
m=\rho V,
\]

with \(V=\frac43\pi r^3\) for a sphere, \(V=\pi r^2L\) for a cylinder or wire, \(V=LWH\) for a block, \(V=\pi(r^2+h^2)t\) for a thin shell, and \(V=\pi r_f^2t_f+2\pi rht_w\) for an open vessel. The vessel wall is solved from the observed mass,

\[
t_w=\frac{m/\rho-\pi r_f^2t_f}{2\pi rh},
\]

and clamped to a positive, physically plausible gauge. Thin ceramic stock uses the fixed gauge \(t=4.5\) mm and aspect ratio \(h/r=0.28\) as a prior when no dimensions are supplied.

## Granular beds

A grain chain is modelled as parallel Hertz contacts. For \(n_c\) chains over \(n_l\) layers the normal stiffness is

\[
k=\frac{4}{3}E^*\sqrt{R}\,\frac{n_c}{n_l^{3/2}},
\]

and the tangent stiffness at indentation \(\delta\) is \(k_t=\tfrac32k\sqrt{\delta}\). The grain impact pulse is shaped by the Hertz contact time and the receiver's radiation coherence; the bed modes are then rendered through the same modal bank as other bodies.
