# Extraction physics

This file records the formulas used by `extraction/` to turn telemetry into a causal observation. Extraction never runs a renderer or a modal bank; it estimates work, force, speed and event energy, then hands those quantities to physics and render.

## Causal resampling and smoothing

Authored traces are sampled at their own rate. Samples are held to 48 kHz with

\[
x[n]=x(t_k),\qquad t_k=\max\{t_i\le n/f_s\},
\]

and before the first authored sample the channel is zero. A one-pole smoother uses

\[
\alpha=1-e^{-1/(\tau f_s)},
\qquad
y[n]=\alpha x[n]+(1-\alpha)y[n-1].
\]

These are `dsp._causal_hold_to_48k` and `_causal_one_pole_lp`. Every branch applies them only forward in time, so sample \(n\) never depends on a later authored sample.

## Contact kinematics

An impact event carries the normal kinetic energy

\[
E=\frac12m v_n^2,
\]

and a measured impulse packet carries

\[
E=\frac{I^2}{2m},
\qquad
v=\frac{I}{m}.
\]

A seam tick lifts the loaded leading edge over a panel step \(s\):

\[
E=\min\left(\frac12m v^2,\;F_Ns+\frac12m(\Delta v_z)^2\right).
\]

A rail clank uses the transverse velocity change, \(E=\tfrac12m(\Delta v_\perp)^2\).

## Force from power

When a joint trace carries power \(P\) and slip speed \(v\), the inferred tangential force is

\[
F_t=\frac{P}{\max(v,v_{\mathrm{res}})},
\]

where \(v_{\mathrm{res}}\) is the recorder resolution. The corresponding normal load is \(F_t/\mu\). Without a measured clamp force the normal load is bounded by the weight,

\[
F_N=\min\left(\frac{P}{\mu\max(v,v_{\mathrm{res}})},mg\right).
\]

A measured `recorded_load_n`, clamp force or torque channel takes precedence; a torque is converted with \(F=T/(r\mu)\). These are the `normal_from_work` and thread paths in `branches/joint/archive.py` and `branches/joint/families.py`.

## Keyway and detent work

For a keyway with normal load \(F_N\), friction coefficient \(\mu\) and tangential speed \(v\), the instantaneous friction power is

\[
P_f=\min\left(\mu F_N|v|,P_{\mathrm{avail}}\right),
\]

where \(P_{\mathrm{avail}}\) is the measured meter power or the kinematic bound `_keyway_kinematics`. When the normal load falls from \(F_{k-1}\) to \(F_k\) across a sample, the released elastic energy is

\[
W_{\mathrm{stored}}=\frac{F_{k-1}^2-F_k^2}{2k_e}.
\]

A driven cam may add work during the same stroke,

\[
W_{\mathrm{cam}}=\mu F_{k-1}\,|\omega_{k-1}|\Delta t\,(1-F_k/F_{k-1}),
\]

and the emitted detent energy is \(\min(W_{\mathrm{stored}}+W_{\mathrm{cam}},P_f\Delta t)\). The detent event is then partitioned by the contact meter rather than counted twice.

## Fracture work

Brittle and timber branches maintain an elastic work reservoir. Its increment over an interval is the causal integral of the measured power,

\[
\Delta W=\int_{t_0}^{t_1}P(t)\,dt,
\]

released only at damage thresholds or fibre crossings. Porcelain crush emits at fracture fractions 0.5 and 1.0, reconciling against already-emitted events within 50 ms. Wedge cleave advances the crack front

\[
x(t)=L\sin\alpha(t),
\]

and groups bridging fibres with spacing

\[
s=\pi\sqrt{2L\,r_q\,\tau},
\]

where \(r_q\) is the wood surface roughness and \(\tau\) the texture scale. A new bundle crossing releases the stored work not already metered. These are `_finish_porcelain_crush` and `_finish_wood_cleave` in `branches/deformation/fracture.py`.

## Fluid entry

A dropped body loses speed to quadratic drag,

\[
m\frac{dv}{dt}=-\frac12\rho C_dAv^2,
\]

so along the submerged path \(v(z)=v_0e^{-kz}\) with \(k=\rho C_dA/(2m)\). The travel time to depth \(z\) is

\[
t=\frac{e^{kz}-1}{k v_0},
\]

and the kinetic-energy share retained at that depth is \(e^{-2kz}\). The splash event keeps \(1-e^{-2kz}\) of the entry energy and the floor tap keeps \(e^{-2kz}\). The surface-wave decay after seating uses the basin period

\[
T=2\pi\sqrt{\frac{R}{1.841g}},
\]

with the envelope \(e^{-t/(T/3)}\). These are `_finish_fluid_drop` and `_finish_surface_slap` in `branches/fluid/body.py`.

## Fluid gates

A flat paddle slap is detected from the falling edge of wetted power. The capillary length sets the droplet radius,

\[
r_c=\sqrt{\frac{\sigma}{\rho g}},
\]

where \(\sigma\) is surface tension.

and the free-fall time over the paddle depth sets the departure delay,

\[
t_f=\sqrt{\frac{2d}{g}}.
\]

Droplets are emitted at \(t+t_f\) and \(t+2.5t_f\) with radii \(r_c/\sqrt{m}\) and amplitudes \(0.018/m\). A generic liquid impact uses the same gated power and bubble-rate envelope without the paddle-specific droplet train.

## Pour, fill and shake

An untraced pour integrates metered jet power into volume,

\[
V(t)=\frac{1}{\rho gH}\int_0^tP(\tau)\,d\tau,
\]

and the fill fraction is \(\mathrm{clip}((V_0+V)/V_{\mathrm{cup}},0,0.98)\), with \(V_{\mathrm{cup}}=\pi R^2H\). The bubble rate is

\[
\dot n=135\left(\frac{P}{0.11}\right)^{0.90}+65\,\dot{\mathrm{crest}},
\]

capped at 290 Hz and damped by \(\nu^{-0.82}\). The flow modulation is \(0.48+0.88\,\mathrm{fill}+0.45\,\mathrm{crest}\), clipped to \(2.05\).

A sustained shake must lift the inventory by one cup radius,

\[
W_{\mathrm{lift}}=\rho V gR,
\]

before it counts as a pour. The gentle slosh uses the cup fill \(V/(\pi R^2H)\), the first slosh period

\[
T=2\pi\sqrt{\frac{R}{1.841g}},
\]

and the free-fall time \(t_f=\sqrt{2d/g}\) for its droplets.

## Granular discharge and arrival

A tilted cup releases grains above the free surface. With tilt \(\alpha\), static friction \(\mu_s\), and dynamic friction \(\mu_d\),

\[
a=g(\sin\alpha-\mu_d\cos\alpha),
\qquad
t=\sqrt{\frac{4R}{a}},
\]

and the lip rate per surface layer is

\[
\dot N=\max\left(1,\frac{R}{r_g}\right)\frac{\sqrt{2gR}}{2r_g}.
\]

The number of layers is \(\max(1,\min(1+\sqrt{R/(2r_g)},\tan(\alpha-\arctan\mu_s)))\).

A block footprint \(A\) scatters into

\[
n=\frac{A}{2\sqrt3\,r^2}
\]

grain strikes. The arrivals spread over the flight time

\[
t_f=\frac{2}{g}\sqrt{\frac{2W}{mn}}.
\]

A coarse DEM grain is scaled by \((r_{\mathrm{sim}}/r_{\mathrm{true}})^3\), and its mass is divided by the same factor so the resolved grain carries the true material density.

## Deformation work release

A release window integrates contact-gated power,

\[
W(t_0,t_1)=\int_{t_0}^{t_1}P_{\mathrm{contact}}(t)\,dt.
\]

A freed spring releases \(E=\tfrac12kx^2\). A paper burst releases half the work since the previous burst; a fan rib releases \(0.18\) of the work since the previous rib; a velcro burst releases the fraction of the interval that lies inside the engaged patch. These shares are applied to the measured work, never to a second estimate of the same event.
