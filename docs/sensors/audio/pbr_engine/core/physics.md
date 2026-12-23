# Contact and modal contracts

This file records the physical formulas behind the primitives in `core/`. Each section names the function that implements it; the code is authoritative for the discretisation and branch conditions.

## Symbols

| Symbol | Meaning | Value or source |
|---|---|---|
| \(f_s\) | sample rate | 48 000 Hz |
| \(\rho_0\) | air density | 1.204 kg/m³ |
| \(c_0\) | speed of sound | 343 m/s |
| \(Z_0\) | air characteristic impedance | \(\rho_0 c_0\) |
| \(T_{60}\) | time for the pressure envelope to fall by 60 dB | per mode |

## Two-body contact

The contact pair is reduced to an equivalent curvature radius \(R\) and an effective modulus \(E^*\). For body \(i\) with contact modulus \(E_i\) and Poisson ratio \(\nu_i\),

\[
E^* = \left(\sum_{i\in\{a,b\}} \frac{1-\nu_i^2}{E_i}\right)^{-1}.
\]

A body whose `face_indentation` flag is set contributes its perpendicular modulus. The curvature radius is the harmonic sum

\[
R = \left(\frac{1}{R_a}+\frac{1}{R_b}\right)^{-1},
\]

falling back to \(\min(R_a,R_b)\) when the sum is zero. The Hertz stiffness is

\[
k_H = \frac{4}{3} E^* \sqrt{R},
\]

and the elastic contact time for reduced mass \(m\) and approach speed \(v\) is

\[
t_c = 2.87\left(\frac{m^2}{R\,E^{*2}\,v}\right)^{1/5}.
\]

These are `reduced_modulus`, `_contact_radius`, `hertz_duration` and `compute_two_body_contact_law`.

## Hunt–Crossley dissipation

The impact kernel uses a Hunt-Crossley coefficient \(\alpha\) (`diss_hc`, units s/m). For positive approach speed \(v\) in m/s the dimensionless loss parameter is \(b=\alpha v\). The post-impact restitution \(e\) is the solution of

\[
-u-\ln(1-u)=b-\ln(1+b),\qquad u=be,
\]

so that \(e=u/b\) for \(b>0\), with elastic limit \(e=1\) at \(b=0\). `_hc_b_from_restitution` solves for \(b\) given \(e\). `physics/contact.py` divides the result by \(v\) to obtain \(\alpha\). `_restitution_from_hc_b` performs the inverse dimensionless conversion. The contact compiler derives \(e\) from the material loss factors,

\[
e=\exp\!\left(-\frac{\pi}{2}\,\eta\,\sqrt{1+k_d t_c/m}\right),
\]

where \(\eta\) is the larger loss factor of the pair and \(k_d\) is an optional contact dashpot. The square root is the `damping_scale` term in `compute_two_body_contact_law`.

## Series compliance and plastic flow

A local flexural compliance \(C\) is added in series at the turning point. Its energy balance is

\[
W=\frac{2}{5}k\delta^{5/2}+\frac{1}{2}C\left(k\delta^{3/2}\right)^2,
\]

and the solver finds the root \(\delta\). The equivalent Hertz stiffness reported to the renderer is

\[
k_{\mathrm{eq}}=\frac{F^{5/2}}{(2.5W)^{3/2}}.
\]

Gross plastic flow is compared against the indentation hardness \(H\). The Hertz patch radius is

\[
a=\left(\frac{3F R}{4E^*}\right)^{1/3},
\]

and the mean pressure is \(F/(\pi a^2)\). Above \(H\), the extra travel \(a^2(H_{\mathrm{mean}}/H-1)/R\) is placed in series and the restitution is scaled by \((H/H_{\mathrm{mean}})^{5/8}\). These are the `_plastic_law` and `_contact_compliance` steps in `physics/impact/assembly_steps.py`.

## Modal decay

Each compiled mode is a damped oscillator. A pressure envelope that decays by a factor of 1000 in \(T_{60}\) has

\[
\gamma=\frac{\ln 1000}{T_{60}},
\qquad
\eta=\frac{\ln 1000}{\pi f T_{60}}.
\]

`ModalBank.with_damping_load` adds a parallel damping resistance \(R_d\) through the amplitude rate

\[
\gamma'=\gamma+\frac{R_d}{2m},
\]

and recomputes \(T_{60}=\ln 1000/\gamma'\) and \(\eta\) from the new rate.
