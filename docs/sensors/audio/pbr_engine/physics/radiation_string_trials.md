# Earlier string and radiation load trials

[Radiation experiment index](radiation.md#radiation-experiments)

The [production comparisons](radiation_baselines.md) hold the air, exterior, release and pick baselines interleaved with these trials.

| Trials | What to reuse |
|---|---|
| [91](radiation_string_trials.md#91-can-mean-traction-remove-the-endpoint-loss)–105 | Work and frequency counterexamples. Compare with [93](radiation_baselines.md#93-how-much-error-remains-after-exact-evolution-of-a-radiation-fit) and [99](radiation_baselines.md#99-can-a-passive-fit-resolve-weak-radiation) for the exterior fit. |
| [107](radiation_string_trials.md#107-can-coupled-frequencies-keep-two-waves-in-phase)–118 | The two release states come from [106](radiation_baselines.md#106-how-much-of-a-simulated-pluck-do-independent-waves-capture). The coupled update in [111](radiation_baselines.md#111-can-a-step-preserve-the-axial-motion-inherited-at-release) retains axial motion missed by independent waves. |
| [120](radiation_string_trials.md#120-how-fast-are-the-isolated-string-steps-at-comparable-state-error)–127 | Timing and refinement controls for the [release](radiation_baselines.md#119-can-the-nonlinear-string-exchange-work-with-the-a05-soundbox) and [pick](radiation_baselines.md#124-can-a-prescribed-pick-drive-the-lifted-string). The indicator study in [126](radiation_string_trials.md#126-can-inexpensive-indicators-detect-bad-individual-steps) does not bound accumulated error. |
| [125](radiation_string_trials.md#125-how-does-the-exterior-load-feed-back-into-a-free-release), [128](radiation_string_trials.md#128-can-a-passive-fit-preserve-power-when-wall-and-vent-flows-cancel)–129 | The geometry and cancellation tests underpin the [propagation comparison](radiation.md#130-when-do-monopole-dipole-and-quadrupole-moments-predict-the-far-field). The free release omits pick contact. |

#### 91. Can mean traction remove the endpoint loss?

Repeat Trial 89 with a straight local displacement path over normalized time $s\in[0,1]$. Keep the same endpoint $U$ for a given $d$. Use the mean of $t(s)=\operatorname{clip}(T+sd,-x,x)$ for both oscillator reaction and drive work. For $d\ne0$ the free fraction $p=(U-T)/d$ gives

$$
\bar t=U-dp^2/2,\qquad \partial_d\bar t=p^2/2,\qquad
d\bar t=(U^2-T^2)/2+x|T+d-U|.
$$

At zero displacement use $T$ and a zero solver slope at that evaluation. Integrate $\bar t$ and its slope on the same split intervals with two Gauss nodes. The force in the scalar solve is now $\int\bar t\,d\mu$. The reported closing force still integrates the retained endpoint. Work has no separate $N$ term.

For two paths, $n_i=d_i-t_i'$ belongs to the normal cone at $t_i$ almost everywhere. Monotonicity gives $(|\delta t|^2/2)'\le\delta t\,\delta d$. Integration in time and space bounds the incremental storage change by $\delta F\,\delta d$ with the mean force. Thus Trial 89's cancellation and state bound survive. Its heat estimate uses only endpoint clipping and damping. With 64 uniform knots the peak combined norm was 0.00150 against final $B=0.549$, and peak heat error was 0.00174 against 25.81. Peak mean and retained closing force errors were 0.000131 and 0.000134 respectively.

**Time refinement.** Compare uncompressed histories at original endpoints to an explicit RK4 diagnostic with 32 subdivisions per step and 4096 spatial midpoint particles. At each stage clip from the opening traction using the elapsed fraction of the imposed increment plus $g$ times the stage displacement change. Use RK weights for work and damping, then clip once for closing state and heat. The table gives peak absolute differences. Times include history recording, with a median of three warmed runs for the single-step mean and one run otherwise.

| Reaction and subdivisions | Velocity | Closing force | Work | Heat | Python µs per substep |
|---|---:|---:|---:|---:|---:|
| Endpoint 1 | 0.07135 | 0.06421 | 89.69 | 0.21095 | 152.2 |
| Mean 1 | 0.01318 | 0.01196 | 0.20964 | 0.20444 | 159.2 |
| Mean 2 | 0.00329 | 0.00300 | 0.05255 | 0.05041 | 159.2 |
| Mean 4 | 0.000819 | 0.000745 | 0.01313 | 0.01256 | 158.2 |
| Mean 8 | 0.000205 | 0.000187 | 0.00326 | 0.00314 | 149.2 |
| Mean 16 | 0.0000513 | 0.0000463 | 0.000793 | 0.000784 | 128.3 |

Mean work rose from 26.3209 to 26.4366 against 26.4370 for RK4. Mean balances closed within 7e-13. The roughly fourfold error reduction per halving is empirical. Changing the diagnostic from 16 subdivisions and 2048 particles to 32 and 4096 gave peak differences of 9.18e-5 in work and 1.87e-6 in heat. Both runs counted 969 substeps with opposite endpoint signs of local drive velocity. A single clip can miss reversal history, and the finer diagnostic still had a 3.03e-5 peak energy defect. Joint refinement does not isolate time and spatial errors or certify a convergence order.

Trials 88–91 test local laws and prescribed histories. They make no production solver change.

#### 92. Which projection cancels power between unlike time bases?

Trials 92–96 are numerical experiments. They leave the production solvers unchanged. Timings refer to local Python runs. Relative history errors use the Euclidean norm over all reported samples and components.

Start two dimensionless oscillators at rest and integrate to time 48. For $i=1,2$ use $\dot q_i=\omega_i v_i$, $\dot v_i=-\omega_i q_i-0.2v_i+f_i$ with $\omega=(2,3.5)$ and add $\cos(2t)$ to the first acceleration. The reference coupling $(f_1,f_2)=3(-v_2,v_1)$ cancels internal power pointwise. DOP853 at relative and absolute tolerances $10^{-12},10^{-14}$ agreed with the coupled exponential within 4.15e-12 per component, including the cosine and sine drive states.

On $s\in[0,1]$ within each step use columns $P=(1,s,s^2,s^3)$ and $Q=(1,\cos\alpha s,\sin\alpha s)$ with $\alpha=\pi$. Sample at 16 Gauss nodes with diagonal weights $W$. Define $G_P=P^TWP$, $G_Q=Q^TWQ$, $C=P^TWQ$ and velocity coefficients $a=G_P^{-1}P^TWv_1$, $b=G_Q^{-1}Q^TWv_2$. Set

$$
X=G_P^{-1}C,\qquad Y=G_Q^{-1}C^T,\qquad
f_1=-3PXb,\qquad f_2=3QYa.
$$

Propagate each oscillator with its prescribed basis loads by augmenting the exponential with polynomial and harmonic generators. Since sampled velocities depend linearly on opening state and load coefficients, solve the seven simultaneous load equations by substitution. The quadrature work is $3h(-a^TCb+b^TC^Ta)=0$. This identity uses the weighted adjoint $Y$, and only covers the chosen quadrature.

| Method at $h=0.5$ | Mechanical state error | Peak absolute internal work per step | Mechanical spectral radius |
|---|---:|---:|---:|
| Weighted adjoint | 0.001996 | 2.50e-16 | 0.9718 |
| Replace $Y$ by $X^T$ | 1.09e76 | 2.70e153 | 6.3544 |
| Project each opposite velocity directly into the receiving basis | 0.001010 | 1.97e-4 | 0.9718 |

Independent DOP853 integration of each solved load at tolerances $10^{-13},10^{-15}$ gave peak internal work 5.12e-15 for the adjoint and confirmed the direct projection defect. At $h=1$ the adjoint error rose to 0.01756 and the second velocity's steady phase lag relative to the exact response was 0.291°. Reducing the polynomial space to two terms raised the error to 0.746 despite work cancellation. At $h=0.5$, $\alpha=0.001$ raised the trigonometric Gram condition number to 2.46e15 and the adjoint work defect to 8.45e-5. Trial 96 separates basis conditioning from lost motion.

At $h=0.5$, $\alpha=\pi$ the two cached six-by-six double matrices for evolution and work used 576 bytes. Setup took 302 µs and replay with history recording took 1.71 µs per step, medians of seven warmed batches of 30 setups or 100 histories.

#### 94. Can one tension history represent the string?

Take a fixed-end string of length $L=0.65$ m, linear density $\mu=0.005$ kg/m, tension 80 N, axial stiffness $EA=20000$ N and bending stiffness $10^{-4}$ N m² without damping. Use $n=12$ sine modes each for longitudinal displacement $u$ and transverse displacement $y$. Start at rest with only $y_1=4$ mm and $y_3=0.7$ mm displaced. Apply 0.25 N to transverse mode 1 for 8 ms. Write $k_j=j\pi/L$ and define

$$
D_j[f]=-\frac{2}{\mu L}\int_0^L k_j\cos(k_j x)f(x)\,dx,\qquad
A=EA\,y_x^2/2,\qquad S=A+EA\,u_x.
$$

Use the linear modal frequencies squared $EA\,k_j^2/\mu$ and $(80+10^{-4}k_j^2)k_j^2/\mu$. Add axial acceleration $D_j[A]$, transverse acceleration $D_j[(\Pi_p S)y_x]$ and the external force divided by modal mass $\mu L/2$ in its driven mode. Here $\Pi_p$ retains cosine orders zero through $p$ on $2n+1$ uniform spatial midpoints. Squaring the slope creates sums and differences of mode indices up to $2n$.

Start each block with free motion at six Gauss times. Interpolate axial loads and apply the string propagator's Duhamel integrals to recover longitudinal motion, then update stress and transverse motion. Repeat until the largest transverse coefficient change is at most $10^{-15}$ m, allowing 32 iterations. At 160 blocks the runs needed at most four. The stress expansion uses $6(p+1)$ doubles per block, 1,200 bytes at $p=24$, excluding modal arrays and operators.

Compare with DOP853 using the full modal bank forces at tolerances $2\times10^{-12},2\times10^{-18}$. Errors are peaks at block boundaries. Velocity uses spatial RMS over both directions and balance uses the bank energy change minus external work. Times are medians of three warmed histories excluding setup. The frozen comparison omits axial forcing and holds the opening mean excess tension $EA\sum_j(k_j y_j)^2/4$ during analytic propagation. The $p=0$ run still evolves axial motion and updates mean stress within each block.

| 160 blocks | Velocity error (m/s) | Work error (J) | Balance defect (J) | ms |
|---|---:|---:|---:|---:|
| Frozen | 0.290 | 4.23e-7 | 1.50e-4 | 2.15 |
| $p=0$ | 0.00685 | 1.42e-7 | 1.57e-5 | 9.26 |
| $p=2$ | 0.00257 | 1.73e-8 | 2.78e-6 | 9.04 |
| $p=6$ | 1.30e-6 | 9.15e-14 | 4.47e-12 | 9.29 |
| $p=24$ | 7.27e-11 | 2.06e-18 | 1.98e-15 | 9.85 |

Move the third-mode displacement to mode 5 at 0.42 mm, preserving its peak slope. At 160 blocks velocity errors for $p=6,10,24$ became 0.00101, 3.10e-5 and 1.26e-8 m/s. Doubling the block count left the first two errors nearly unchanged and reduced the last to 5.86e-12 m/s. Loosening reference tolerances by 100 changed this case by 8.66e-10 m/s on the 321-point grid. Even the original six- and twelve-mode references differed by up to 0.00118 m/s in individual shared axial velocity coefficients. Agreement at fixed mode count leaves continuum accuracy open.

#### 95. What does a zero endpoint increment hide?

Repeat 32 dimensionless steps of duration $h=0.125$ from rest with zero traction. Use 512 midpoint thresholds $x$ on $[0,1]$ weighted by $2x/512$. For normalized time $s$ prescribe $P_8(s)$ with $P_b(s)=bs-24s^2+16s^3$. Both endpoints vanish. For a trial oscillator increment $B=g\Delta q$ approximate total motion by $P_{8+B}$, freezing the feedback velocity throughout the step.

Split at interior roots of $b-48s(1-s)=0$. On each monotone piece of increment $d$, set $U=\operatorname{clip}(T+d,-x,x)$ and $R=T+d-U$. Per threshold add heat $x|R|$ and work $(U^2-T^2)/2+UR$. For the time integral of traction, integrate $T+P_b(s)-P_b(s_{\mathrm{start}})$ until saturation and $U$ thereafter. Locate saturation by 48 bisections for slipping thresholds. Carry $U$ into the next piece. Let $I$ denote the weighted traction integral over the full normalized step and $W$ the weighted total work.

At $B=0$ one step gave closing force 0.114044, $I=-0.018159$, work 0.197531 and heat 0.182899. A separate chain of 65,536 clips with trapezoidal force integration agreed within 9.66e-10 for all four. A straight path between the same endpoints gives zero for every quantity.

For $\dot q=v$, $\dot v=-q-\gamma v-gF$ with weighted traction $F$, $g=2$ and $\gamma=0.25$, iterate from the zero-force estimate to successive differences below 2e-15 in $B$ using

$$
B=\frac{gh(2v-hq)-(gh)^2 I}{2+\gamma h+h^2/2},\qquad
\bar v=B/(gh),\qquad q^+=q+h\bar v,\qquad v^+=2\bar v-v.
$$

Charge the drive $W-BI$ and damping $\gamma h\bar v^2$. Compare to RK4 with 1,024 subdivisions per step, clipping from each subdivision's opening traction at each stage using the actual stage displacement and prescribed path. Integrate drive power and damping with RK weights and accumulate slip heat at subdivision endpoints.

| Feedback model | Final drive work | Final heat | Final velocity | Peak balance defect |
|---|---:|---:|---:|---:|
| Straight path | 0 | 0 | 0 | 0 |
| Cubic with frozen feedback velocity | 7.45553 | 7.44080 | 0.001389 | 1.51e-15 |
| Subdivided RK4 | 7.49540 | 7.48003 | 0.014054 | 3.98e-7 |

Balance includes oscillator energy and weighted $T^2/2$. Event splitting recovered most heat but left a peak velocity error of 0.0477. Changing RK4 from 256 to 1,024 subdivisions changed velocity by at most 1.76e-7 and heat by 4.72e-5. Changing from 128 to 512 thresholds at the finer time resolution changed heat by up to 4.74e-4. For 512 thresholds the straight and event runs took 8.66 and 6,140 µs per step respectively over three warmed histories (median). Peak traced allocations in separate histories were 22,376 and 54,560 bytes. The event cost includes repeated bisection inside the feedback solve.

#### 96. Can a stable basis still miss a direction?

Repeat Trial 92 at $h=0.5$. With $\operatorname{sinc}(z)=\sin(z)/z$ continued at zero, replace the trigonometric columns by

$$
1,\qquad s\operatorname{sinc}(\alpha s),\qquad
\tfrac12 s^2\operatorname{sinc}^2(\alpha s/2).
$$

For nonzero $\alpha$ these span the same functions. At zero they retain the quadratic limit. Propagate the three load coefficients with derivative $(c_1,c_2,-\alpha^2 c_1)$ for opening coefficients $(c_0,c_1,c_2)$ and read the first component. Use thin QR on both sample matrices scaled by $\sqrt W$. Write the orthonormal columns as $U,V$ and couple with $C=U^TV$ and $C^T$, converting solved coefficients back through the triangular factors. At $\alpha=0.001$ the coupling system condition number fell from 1.07e13 to 2.18 and peak discrete work fell to 2.40e-16.

The four-by-three $C$ has a left null direction $r$ even when its three reported singular values are all close to one. Append $Ur$ to the weighted second space and repeat QR. For the first velocity moments $a=U^T\sqrt W v_1$ measure the relative loss $\|(I-CC^T)a\|/\|a\|$ over the history, recomputing $C$ after enrichment.

| $\alpha$ | State error before | State error after | Moment loss before | Moment loss after |
|---|---:|---:|---:|---:|
| 0.001 | 0.00115 | 2.74e-5 | 0.00404 | 7.70e-16 |
| $\pi$ | 0.00200 | 6.77e-5 | 0.0296 | 0.000120 |
| $40\pi$ | 0.171 | 0.146 | 0.241 | 0.213 |

At $\pi$ the smallest reported singular value stayed at 0.99843 while enrichment reduced the second velocity phase error from 0.00563° to 0.0000441°. In this timing run the original, QR and enriched setups took 1.35, 1.70 and 1.75 ms using Trial 92's protocol. Both QR variants retained the 576-byte cache and took 1.70–1.75 µs per step.

**Quadrature aliasing.** At $40\pi$ the enriched basis oscillates through 20 cycles per step. With 16 nodes the peak discrete work was 2.31e-16, yet independent DOP853 integration of the first four solved steps found peak internal work 4.94e-4. Raising quadrature to 64 and 128 nodes reduced the audited peaks to 7.60e-10 and 3.07e-16. The corresponding full history state errors were still 0.08183 and 0.08180. Resolving the work integral leaves a separate error from the limited overlap of the two motion spaces.

#### 97. Can the solved velocities reveal a missing harmonic?

Trials 97–100 describe experimental prototypes. Production solvers are unchanged. Timings are local Python measurements.

Repeat Trial 92 for 96 steps at $h=0.5$ with drive $\cos(\Omega t)$. Use 96 Gauss nodes per step and predeclare a dictionary of shifted Legendre degrees 0–10 plus sine and cosine at phase $\beta s$, $\beta=40\pi+1$. Begin with cubics on the first port and the weighted least-squares polynomial approximations to $1,\cos(\pi s),\sin(\pi s)$ on the second. Use Trial 96's QR coupling and exponential responses to the dictionary loads.

Stack both solved velocity histories side by side in $H$, one column per port per step, with rows weighted by the square roots of the quadrature weights. For each weighted orthonormal basis $U$ form

$$
R_U=H-U(U^TH),\qquad e_U=\|R_U\|_F/\|H\|_F.
$$

Take the larger residual ratio, fit its leading left singular vector by least squares in the weighted dictionary, append to that port and repeat QR. Solve the whole history again. Stop below $10^{-5}$, at dictionary capacity on the selected side or after 12 passes. Compare second velocity histories against the coupled exponential by relative Euclidean error at step boundaries and separately at weighted interior nodes.

| Drive $\Omega$ | Basis | Ranks | Larger residual ratio | Boundary error | Interior error |
|---|---|---|---:|---:|---:|
| 2 | Initial | 4, 3 | 0.0302 | 0.00183 | 0.00694 |
| 2 | Adapted | 6, 6 | 4.99e-6 | 4.38e-9 | 4.26e-7 |
| 7 | Adapted | 7, 7 | 7.14e-6 | 4.67e-10 | 8.78e-7 |
| $\beta/h$ | Frozen from 2 | 6, 6 | 0.998 | 2.81e-5 | 0.993 |
| $\beta/h$ | Shared degree 6 | 7, 7 | 0.997 | 1.74e-5 | 0.992 |
| $\beta/h$ | Polynomial additions only | 10, 9 | 0.992 | 4.40e-7 | 0.971 |
| $\beta/h$ | Adapted | 7, 7 | 7.56e-6 | 1.27e-5 | 4.27e-5 |

The high drive adds 20 full cycles to the phase advance of the drive at 2. Boundary samples hide those cycles. Restricting additions to polynomials gave the smallest boundary error among the high-drive cases shown while missing almost all the interior motion. The successful search had the high harmonic available from the start. Its residual is a refinement signal, with no guarantee that it bounds output error.

For the high drive, increasing the node count to 160 reproduced the adapted interior error to three significant figures. Independent DOP853 integration of the first four adapted steps with solved loads gave peak absolute internal work 2.71e-19. Across drives, preparing responses took 3.07–3.18 ms, learning took 14.2–18.9 ms, solving with the learned bases took 44–45 µs and applying the cached map for all 96 steps took 62–63 µs (median of seven warmed batches per operation). Learning uses the full trajectory offline.

#### 98. Which feedback velocity preserves friction work?

Repeat Trial 95 with $m$ equal pieces per step. On each piece of duration $d=0.125/m$, let $r$ run from zero to one, $Jf(r)=\int_0^r f(z)\,dz$ and $\Pi$ project onto the first $n$ shifted Legendre polynomials. Solve for the velocity derivative $a$ with respect to $r$ using

$$
V=v+Ja,\qquad U=\Pi V\ \text{or}\ V,\qquad Q=q+dJU,\qquad
a=-d\Pi(Q+0.25U+2F).
$$

Use the restriction of $P_8$ to the piece plus $2(Q-q)$ for the contact path. Split at its stationary points and integrate the traction moments by polynomial primitives with Trial 95's saturation search. Iterate from zero force until the largest coefficient change falls below $10^{-15}$, allowing 32 iterations. Advance with $Q(1),V(1)$. Charge drive work $\int F\,dP_8$ and damping $0.25d\int_0^1 U^2\,dr$.

For projected feedback, $\int Va=\int Ua$ and $U$ belongs to the test space, so testing the acceleration equation with $U$ recovers the kinetic energy increment and the same contact work used by the friction law. Continuous feedback carries one extra degree outside that space. Measure the endpoint gap between $U$ and $V$ at both ends of every piece. Measure peak absolute errors and Trial 95's cumulative balance defect at the 32 step boundaries.

| Feedback | $n$ | $m$ | Velocity error | Heat error | Balance defect | Endpoint gap | ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Projected | 1 | 1 | 0.0477 | 0.0393 | 5.33e-15 | 0.00221 | 12.4 |
| Projected | 4 | 1 | 9.66e-6 | 0.00175 | 1.78e-15 | 0.0120 | 15.8 |
| Continuous | 4 | 1 | 3.33e-6 | 5.54e-5 | 2.92e-4 | 1.82e-17 | 17.5 |
| Projected | 4 | 4 | 4.65e-8 | 2.09e-6 | 4.44e-15 | 1.80e-4 | 22.2 |
| Continuous | 4 | 4 | 4.06e-8 | 5.58e-7 | 2.57e-7 | 6.94e-18 | 24.7 |

Times are medians of three warmed histories. Trial 95's RK4 reference with 32,768 subdivisions per step took 26.8 s for the history and ended at heat 7.48009520. Refining from 8,192 subdivisions changed velocity by up to 6.63e-9 and heat by 6.68e-7. The smallest heat discrepancy falls within that observed variation. All runs used the same 512 thresholds, so this comparison isolates time discretization at fixed threshold resolution.

#### 100. Does convolution close on a small string basis?

Use Trial 94's full stress with $N=12,24$ modes per displacement. Keep $y_1=4$ mm and replace the other initial displacement by $y_j=2.1/j$ mm for $j=3,5,4$. Define $A\star B=\{|a\pm b|:a\in A,b\in B\}$ and $I=\{1,\ldots,N\}$. Starting from transverse support $B=\{1,j\}$, repeat until $B$ stops changing.

$$
C=B\star B,\qquad A=C\cap I,\qquad B\leftarrow(C\star B)\cap I.
$$

Here $A$ contains longitudinal modes. Keep the entire stress support $C$ including zero and orders above $N$, since their differences with transverse orders can return to the bank. With signed Fourier coefficients $p_{\pm l}=k_l y_l/2$ and $r_{\pm l}=k_l u_l/2$ and ordinary linear convolution $*$, compute

$$
S=EA(r+p*p/2),\qquad
\ddot u_l=-2k_l S_l/\mu,\qquad
\ddot y_l=-\frac{k_l}{\mu}\left[2(S*p)_l+(80+10^{-4}k_l^2)k_l y_l\right]
+\frac{0.25\,\delta_{l1}}{\mu L/2}.
$$

Store equally spaced signed orders using the greatest common divisor of the stress orders as stride. Compare with direct products on $2N+1$ spatial midpoints. Use DOP853 at relative and absolute tolerances $2\times10^{-12},2\times10^{-18}$ over 8 ms, sampling 321 equally spaced times. Zero-fill omitted modes and measure peak velocity difference by the Euclidean norm across both fields divided by $\sqrt2$. For refinement compare only the first 12 modes of each field.

| $j$ | Active axial / transverse at 24 | Velocity difference at 24 (m/s) | Change from 12 to 24 (m/s) | Acceleration µs, convolution / grid | History ms, convolution / grid |
|---|---|---:|---:|---:|---:|
| 3 | Even / odd | 8.58e-14 | 1.29e-7 | 13.8 / 5.96 | 720 / 383 |
| 5 | Even / odd | 1.41e-13 | 4.01e-4 | 13.5 / 5.86 | 1,176 / 613 |
| 4 | All / all | 5.82e-14 | 4.03e-5 | 14.6 / 6.00 | 961 / 496 |

Across both sizes, peak acceleration discrepancy divided by peak grid acceleration on the same states stayed below 1.43e-14. Peak work differences stayed below 3.69e-18 J and convolution energy balance defects below 8.89e-17 J. Agreement at fixed size leaves much larger changes visible under refinement.

Without the cap the largest transverse order triples each pass. For $j=3$ it grew from 3 to 243 after four passes, with 122 possible transverse orders and 244 stress orders. At 24 modes the odd seeds halved the double-precision state from 768 to 384 bytes but required 1,128 bytes for the three signed slope, stress and flux arrays alone. The mixed seed saved no state and used 2,328 bytes for those arrays. Convolution was slower in every tested case. Times at 24 modes are medians of three warmed runs, with 3,000 calls per acceleration batch at sample index 157 and one solve per history run.

#### 101. When is one temporal elliptic function exact?

Use Trial 94's string without forcing. Write $H=EA$, $T=80$ N, $B=10^{-4}$ N m$^2$ and $k=\pi/L$. Start at rest with $y=a\sin(kx)$, $a=4$ mm and $u=0$. If excess tension is prescribed by the spatial mean $H\langle y_x^2\rangle/2$ and axial inertia is omitted, the transverse force preserves this sine. Its amplitude satisfies

$$
\ddot Q+\omega_0^2Q+bQ^3=0,\qquad
\omega_0^2=(T+Bk^2)k^2/\mu,\qquad b=Hk^4/(4\mu).
$$

Use elliptic parameter $m$ throughout, so the modulus in [DLMF 22.13.14](https://dlmf.nist.gov/22.13#E14) and [DLMF 22.11.2](https://dlmf.nist.gov/22.11#E2) is $\sqrt m$. The identity $\mathrm{cn}''=(2m-1)\mathrm{cn}-2m\,\mathrm{cn}^3$ gives

$$
Q=a\,\mathrm{cn}(\Omega t\mid m),\quad
\Omega^2=\omega_0^2+ba^2,\quad m=\frac{ba^2}{2\Omega^2},\quad
f=\frac{\Omega}{4K(m)}.
$$

With $K$ the complete first integral and nome $q=\exp[-\pi K(1-m)/K(m)]$, the coefficient of $\cos(2\pi jft)$ for each positive odd $j$ is

$$
C_j=\frac{2\pi a}{K(m)\sqrt m}\frac{q^{j/2}}{1+q^j}.
$$

Here $m=0.0114131$, $q=0.000717418$ and $f=98.150308$ Hz versus 97.302272 Hz in the linear limit. The first two coefficients are 3.997128 mm and 2.869668 micrometres. Over 65 periods at 128 intervals per period, DOP853 with relative and absolute tolerances $2\times10^{-12},2\times10^{-18}$ agreed within 2.89e-13 m and 1.69e-10 m/s. Downward zero crossings differed from quarter-period offsets by at most 6.62e-11 rad.

| Odd terms retained | Peak displacement error against cn (m) | Peak velocity error (m/s) | Evaluation (µs) |
|---:|---:|---:|---:|
| 1 | 2.87e-6 | 0.00531 | 6.21 |
| 2 | 2.06e-9 | 6.34e-6 | 8.31 |
| 3 | 1.48e-12 | 6.37e-9 | 11.0 |
| 4 | 1.37e-15 | 6.08e-12 | 13.8 |

Local Python timings use 321 equally spaced outputs over 8 ms, with precomputed series coefficients. Direct elliptic evaluation took 38.4 µs and scalar integration 2.88 ms (medians of five warmed batches of 100 evaluations or one solve).

Restoring Trial 94's full local stress immediately gives $\ddot u_2=-3612.93$ and $\ddot y_3=-52.3862$ m/s$^2$. Over the same 8 ms, 24 modes per field gave peak $|u_2|=19.08$ micrometres and $|y_3|=0.289$ micrometres. On the first 12 modes per field, the peak spatial RMS velocity difference from the uniform model was 0.13566 m/s including axial motion and 0.002193 m/s for transverse motion alone. Refinement from 12 to 24 changed the combined velocity by only 1.04e-13 m/s or less. Adding temporal terms to the scalar solution cannot supply these spatial modes.

#### 102. Does local stress admit an exact traveling wave?

Keep axial inertia and bending. On a periodic domain of length $P=1.3$ m, let both displacements depend on $\xi=x-ct$, with slopes $r=u_x$, $p=y_x$, excess tension $S=H(r+p^2/2)$ and $D=\mu c^2$. Integrate the two equations once in $\xi$.

$$
\begin{aligned}
\mu u_{tt}=S_x &\quad\Rightarrow\quad S-Dr=H\langle p^2\rangle/2,\\
\mu y_{tt}=[(T+S)p-By_{xxx}]_x
&\quad\Rightarrow\quad Bp''=(T+S-D)p .
\end{aligned}
$$

Periodicity sets $\langle r\rangle=0$. Choose $p$ antisymmetric under a half-period shift, so $S$ repeats after half a period and the transverse integration constant vanishes. Thus

$$
r=\frac{H(\langle p^2\rangle-p^2)}{2(H-D)},\qquad
S=\frac{H^2\langle p^2\rangle-HD p^2}{2(H-D)}.
$$

Set $p=a\,\mathrm{cn}(\kappa\xi\mid m)$, $\kappa=4K(m)/P$, $b=B\kappa^2$. Here $a$ is a dimensionless slope. With $E$ the complete second integral, $M=\langle p^2\rangle/a^2=(E(m)/K(m)-1+m)/m$. Matching the cubic and linear coefficients in Trial 101's identity requires

$$
a^2=\frac{4mb(H-D)}{HD},\qquad
D^2-[T+b(1-2m)]D-2mbHM=0 .
$$

At $m=0.95$ the positive root $D=81.23345$ N satisfies $0<D<H$. This fixes $a=0.0193153$ and $c=127.4625$ m/s. The sampled $S$ ranged from 1.22544 to 1.24066 N. Trial 101's coefficients through order 33 with phase $2\pi j\xi/P$ reproduced the slope within 4.53e-15. At $x=0$, $y_t=-cp$ reached 2.462 m/s in magnitude, excluding fixed ends.

Initialize $(r,p,-cr,-cp)$ by Fourier projection from 1,024 uniform points. Retain orders $\pm1,\ldots,\pm N$, evaluate products on $4N+1$ points and integrate the slopes and velocities by DOP853 at tolerances $2\times10^{-12},2\times10^{-17}$. Compare with the translated profile on 256 points at Trial 101's 321 output times. Report peak spatial RMS velocity error across both fields and maximum absolute tension error. Times cover one integration and error check per row.

| $N$ | Velocity (m/s) | Initial tension error (N) | Peak tension error (N) | Seconds |
|---:|---:|---:|---:|---:|
| 4 | 0.0539 | 0.128 | 0.168 | 0.384 |
| 12 | 5.75e-5 | 3.22e-4 | 4.35e-4 | 0.944 |
| 24 | 2.78e-9 | 2.12e-8 | 2.75e-8 | 0.703 |
| 32 | 3.85e-12 | 3.01e-11 | 3.71e-11 | 0.872 |

At 24 orders, loosening both tolerances by a factor of 100 left both peak errors unchanged to three significant figures. Much of the tension error was already present in the projected initial data.

#### 103. Can a residual reveal frequencies outside a dictionary?

Repeat Trial 92 with 96 steps of $h=0.5$, shared shifted Legendre degrees 0–6 and 96 Gauss nodes. Use a drive $\sum_j A_j\cos(\beta_j t/h)$ on the first oscillator. Supply the exact drive response to the solver but withhold its phases from the frequency search. Compute polynomial load responses by 12-point Gauss integration of the exponential convolution. For a harmonic acting through column $b$ of a free system with generator $F$, use

$$
(e^{i\beta s}I-e^{Fhs})(i\beta I/h-F)^{-1}b .
$$

For every step sample the first velocity at $s=l/M$, $0\le l\le M$. Remove its degree-six least-squares fit by QR. Apply seven forward differences to each residual column, then apply $(E-z_+)(E-z_-)$ with forward shift $E$ and $z_\pm=\exp(\lambda_\pm h/M)$ from the first free oscillator's eigenvalues. These operations annihilate polynomial and free responses in exact arithmetic.

Stack all sliding windows of width $\lfloor(M-8)/2\rfloor$ as rows. Keep the right singular vectors $U$ with singular values above $\max(10^{-9},10^{-8}\sigma_1)$. Fit $U_{1:}=U_{:-1}R$ by least squares, dropping the first and last rows respectively. For each upper half-plane eigenvalue $z$ of $R$, add sine and cosine at phase $M\arg z$ to both load bases. Rebuild and replay all steps. This search uses the entire trajectory offline.

Set $\beta=40\pi+1$, $M=64$ and amplitudes 1 for one tone or $(1,0.4,0.8)$ for three. Compare the second velocity to the coupled exponential by relative Euclidean error at boundaries and by relative weighted norm over 192 interior Gauss nodes per step.

| Drive phases | Rank | Recovered phases | Interior before / after | Boundary after | Learn / build / replay (ms) |
|---|---:|---|---:|---:|---:|
| 1 | 0 | None | 4.94e-8 / 4.94e-8 | 6.19e-11 | 3.85 / 1.24 / 0.133 |
| $\beta$ | 2 | $\beta$ | 0.992 / 1.01e-7 | 1.42e-10 | 4.05 / 1.13 / 0.134 |
| $1,69.71,\beta$ | 4 | $69.71,\beta$ | 2.20e-4 / 4.90e-8 | 6.14e-11 | 3.96 / 1.52 / 0.137 |
| 93.13, 93.97, 151.1 | 6 | All three | 0.941 / 1.45e-7 | 1.87e-10 | 3.94 / 1.65 / 0.137 |

The close pair case reduced the phase error of the last tone's complex projection from −33.1 degrees to below 5e-12 degrees. Raising solve and audit quadrature to 160 and 256 reproduced the displayed interior errors. Times are medians of five warmed batches of five searches, five builds or 100 cached replays.

Three failures limit interpretation.

- At $M=32,16$ the high tone aliased to 74.3982 and 26.1327 radians per step. Interior errors remained 0.989 and 0.991 despite peak absolute internal work below 4e-21 per step. Increasing quadrature cannot restore missing search samples.
- Add Gaussian noise from NumPy's default generator seeded with 103 to the high-tone residual before differencing, scaling one draw by relative Frobenius norm. At levels $10^{-11},10^{-9},10^{-7},10^{-5}$ the ranks were 2, 2, 14 and 22. The last case returned eleven candidates even though one was within 8.01e-7 radians per step of the target.
- With one unit tone per step advancing continuously in phase and step increments equally spaced from 60 to 150, $M=64,96,128$ returned 14, 16 and 17 candidates. A shared small set of stationary frequencies did not emerge.

#### 104. Can a fixed-end string sustain a periodic standing wave?

Return to Trial 101's unforced local equations. Use sine modes through $N$ for fixed displacements and zero bending moment at the ends. Seek a time-reversible orbit with odd spatial and temporal orders for $y$ and even orders for $u$. With $\theta=\omega t$, expand

$$
y_j=\sum_{\ell=1,3,\ldots,h}Y_{j\ell}\cos(\ell\theta),\qquad
u_j=\sum_{\ell=0,2,\ldots,2h}U_{j\ell}\cos(\ell\theta).
$$

Let $[\,]_\ell$ extract the temporal cosine coefficient, using the mean at zero. With $A=Hy_x^2/2$, Trial 94's projection $D_j$ and $\omega_j^2=(T+Bk_j^2)k_j^2/\mu$, eliminate axial coefficients wherever the denominator is nonzero and solve

$$
U_{j\ell}=\frac{[D_j[A]]_\ell}{Hk_j^2/\mu-(\ell\omega)^2},\qquad
(\omega_j^2-(\ell\omega)^2)Y_{j\ell}=[D_j[(Hu_x+A)y_x]]_\ell,\qquad
\sum_\ell Y_{1\ell}=a .
$$

Use $2N+1$ spatial and $2h+1$ phase midpoints over $[0,L]$ and $[0,\pi]$. Start SciPy's hybrid root solver at $\omega/\omega_1=1.0087$, $Y_{11}/a=1$ with all other transverse coefficients zero. Normalize the amplitude equation by $a$ and transverse residuals by $a\max(|\omega_j^2-(\ell\omega_1)^2|,0.01\omega_j^2)$. Use step tolerance $10^{-12}$ and finite-difference option $\mathrm{eps}=10^{-14}$.

The largest retained transverse coefficient residual was below 1.85e-13 m/s$^2$ in every solve. To expose omitted harmonics, evaluate the full acceleration mismatch at 513 equally spaced times including both ends of a period. Project on $4N+1$ spatial midpoints through order $3N$. Take peak spatial RMS across both fields separately inside orders 1 through $N$ and outside through $3N$. Compare velocities with DOP853 at the same $N$ from the fitted turning point, using Trial 101's tolerances.

| $N,h$ | Inside (m/s$^2$) | Outside (m/s$^2$) | Peak RMS velocity difference (m/s) | Solve / evaluate (ms) |
|---|---:|---:|---:|---:|
| 4, 3 | 0.0400 | 0.0329 | 3.05e-5 | 0.305 / 0.0424 |
| 8, 3 | 0.0400 | 6.15e-9 | 3.05e-5 | 0.397 / 0.0460 |
| 8, 7 | 6.87e-6 | 9.70e-6 | 4.89e-9 | 0.604 / 0.101 |
| 12, 7 | 6.87e-6 | 3.77e-10 | 4.89e-9 | 0.737 / 0.109 |
| 12, 11 | 3.11e-9 | 4.22e-9 | 2.19e-12 | 1.14 / 0.172 |
| 16, 15 | 3.68e-11 | 2.71e-10 | 1.31e-14 | 1.93 / 0.240 |
| 24, 23 | 1.13e-10 | 6.16e-10 | 1.41e-14 | 6.56 / 0.388 |

At fixed $h=3$, doubling $N$ removed most of the exterior defect while leaving the interior defect unchanged. At $(12,11)$ the frequency was 98.14973918 Hz and energy varied by at most 1.74e-17 J from 0.004915797 J. Tightening integration tolerances tenfold left the displayed velocity difference unchanged. Integration took 658 ms. Times are medians of three warmed batches of five solves, 100 evaluations of displacement, velocity and acceleration, or one integration.

The fitted release included $u_2=-9.64633$ and $y_3=-2.72829$ micrometres alongside $y_1=4$ mm, with zero velocities. Integrating a plain first-mode pluck instead changed peak RMS displacement and velocity relative to the prepared trajectory by 7.09 micrometres and 0.13244 m/s over one period. This is evidence for a carefully prepared numerical orbit. The finite projections and one-period checks establish neither an exact continuum solution nor long-term stability.

#### 105. Does amplitude identify a standing wave?

At $(N,h)=(12,11)$, reuse Trial 104's normalized solution as the next initial guess. Increasing $a$ from 0.740 to 0.820 mm in 0.002 mm steps gave $y_3(0)=75.125$ micrometres. Decreasing from 0.860 mm in the same steps or from 4 mm in 0.020 mm steps gave $-7.732$ micrometres. Seeding the third harmonic directly exposed a third solution.

| Seed $Y_{33}$ (µm) at 0.820 mm | $y_3(0)$ (µm) | Frequency (Hz) | One-period peak RMS velocity error (m/s) | Largest remaining multiplier modulus minus one |
|---:|---:|---:|---:|---:|
| 75 | 75.12517 | 97.33982050 | 7.79e-13 | 4.80e-10 |
| -70 | -68.98713 | 97.33957937 | 3.57e-13 | 1.03147e-4 |
| 0 | -7.73169 | 97.33808062 | 1.01e-15 | 5.24e-10 |

The table uses $(16,15)$ with the remaining seed and velocity check from Trial 104. For the Floquet test, integrate the full $4N$-dimensional linearization in phase from the identity through $2\pi$, including perturbations outside the fitted symmetry. With $p=y_x$ and $s=H(u_x+p^2/2)$, vary the stresses as $\delta s=H(\delta u_x+p\,\delta p)$ and $\delta(sp)=p\,\delta s+s\,\delta p$. Remove the two eigenvalues nearest one. For $N=8,12,16$, use $h=N-1$ and DOP853 relative tolerances $2\times10^{-10},2\times10^{-11},2\times10^{-12}$ with absolute tolerances 100 times smaller. The solution with $y_3(0)=-68.98713$ micrometres retained a real multiplier near 1.00010315 at every resolution, evidence of weak linear instability. On the other two solutions and the 4 mm orbit the largest remaining modulus differed from one by less than $6\times10^{-10}$ at $N=16$. This does not establish nonlinear stability.

Descending from 0.860 mm, the maximum normalized equation error through 0.804 mm was 6.95e-12 or less. The next step to 0.802 mm gave 9.83e-7. Fix $r=Y_{33}/a$ instead, solve for $a$ starting at 0.820 mm and minimize $a(r)$ on $[-0.06,-0.01]$ by bounded scalar search with tolerance $10^{-8}$. All three resolutions placed the fold at 0.8025114 mm near $r=-0.033454$. The turn explains why decreasing amplitude ceases to follow this branch.

For interpolation at $(12,11)$, solve independently from Trial 104's seed, take one Newton correction with a complex-step Jacobian (step $10^{-25}$), then fit default SciPy cubic splines to the frequency and all dimensional coefficients. Test every interval midpoint against a fresh solve. Compare velocities first at the reference frequency for one period, then at each model's own frequency over reference period 64, with 513 samples per window. Entries are maxima over midpoints.

| Uniform knots over 3–6 mm | Frequency error (Hz) | Shape error (m/s) | Period 64 error (m/s) | Interior defect (m/s$^2$) | Build (ms) | Query (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.85e-7 | 3.49e-8 | 1.56e-6 | 1.86e-4 | 42.6 | 5.11 |
| 17 | 1.17e-8 | 3.59e-9 | 9.64e-8 | 1.29e-5 | 77.3 | 5.60 |
| 33 | 7.37e-10 | 7.18e-9 | 8.09e-9 | 9.43e-7 | 136 | 7.11 |

Fresh corrected solves took 4.88–5.84 ms. Times are medians of three warmed batches of one build, ten solves or 500 coefficient queries. The late comparison tests interpolation against a periodic representation. Independent one-period integrations at 3.09375 and 5.90625 mm gave peak RMS velocity differences below 4e-11 m/s. Across the fold, knots at 0.70, 0.75, 0.89 and 0.94 mm predicted $y_3(0)=1.337$ micrometres at 0.82 mm, missing all three roots. Even with the reference frequency, velocity error reached 0.0118 m/s. A table needs branch selection as well as amplitude.

#### 107. Can coupled frequencies keep two waves in phase?

Prepare two transverse modes $j_1,j_2$ at rest with amplitudes $a_i=4\,\mathrm{mm}/j_i$. On an $8\times8$ uniform phase grid over the two-torus take $y_{j_i}=a_i\cos\theta_i$. Use Trial 104's axial elimination for $A=Hy_x^2/2$ at harmonic vectors $(0,0),(2,0),(0,2),(1,1),(1,-1)$, replacing $\ell\omega$ by the dot product with $\Omega$. Keep only the transverse fundamentals. Starting from the linear rates, iterate

$$
\Omega_i^2\ \leftarrow\ \omega_{j_i}^2-
\frac{2}{a_i}\left\langle D_{j_i}[(Hu_x+A)y_x]\cos\theta_i\right\rangle_{\theta_1,\theta_2}.
$$

Take positive roots for 60 iterations, checking the last rate change below $10^{-8}$ rad/s. For the independent rates sum projections computed with each slope alone. Keep the coupled axial coefficients for both predictions so both start from the same prepared state at zero phases.

| Orders | Independent frequencies (Hz) | Coupled frequencies (Hz) |
|---|---|---|
| 1, 2 | 98.15034, 196.30913 | 98.69883, 197.40606 |
| 7, 8 | 687.52539, 785.91216 | 675.94516, 772.68050 |

Integrate the full projected equations on $2N+1$ spatial midpoints for 100 linear fundamental periods. Per output interval use 128 steps for the low pair and 256 for the high pair, with 128 intervals per period. Each step composes exact linear half flows around nonlinear velocity kicks at fractional step sizes $c,1-2c,c$ with $c=1/(2-\sqrt[3]2)$. Compare peak weighted error through each horizon divided by $\sqrt{\sum_i(\omega_{j_i}a_i)^2}$. For a diagnostic unavailable to a predictor, replace the predicted phases by the reference arguments of $y_{j_i}-\mathrm i\dot y_{j_i}/\Omega_i$ while keeping fixed amplitudes and rates. Leakage measures reference motion in all other transverse orders using the same scale.

| Orders, $N$ | Independent at 100 (%) | Coupled at 1 / 10 / 100 (%) | Phase aligned at 100 (%) | Leakage at 100 (%) |
|---|---:|---:|---:|---:|
| 1, 2, 8 | 178.31 | 0.687 / 1.038 / 2.808 | 1.754 | 1.653 |
| 1, 2, 16 | 178.31 | 0.687 / 1.038 / 2.806 | 1.755 | 1.655 |
| 7, 8, 16 | 200.86 | 19.07 / 69.19 / 198.37 | 19.43 | 18.16 |
| 7, 8, 24 | 202.66 | 19.32 / 70.28 / 196.79 | 19.80 | 19.03 |
| 7, 8, 32 | 202.66 | 19.32 / 70.28 / 196.79 | 19.80 | 19.03 |

At the largest respective resolutions, final unwrapped reference phases minus coupled predictions were $(-0.0209,0.0183)$ and $(3.80,-8.31)$ radians. For the high pair even perfect phase observations leave substantial motion outside the two transverse orders. Peak physical energy drift of the coupled prediction was 0.317% and 3.34% respectively. Across the table, halving the step from twice the stated size changed the reference by less than 0.0063%. First-period checks against DOP853 at $N=8$ for the low pair and $N=16$ for the high pair differed by less than 0.000004%.

At $N=16$ the low and high pair evaluations took 3.97 and 4.01 ms for 12,801 states (median of five batches of five, rates already computed). Single compiled reference integrations took 2.22 and 4.44 s. The reference resolves far more motion and the prediction timing excludes the rate solve.

#### 108. Which errors survive coupling on the same release?

Return to Trial 106's sample 468 and extend the forecast to eight periods at the same spacing. First integrate the full equations from the four-wave fitted state. Call this replay $r$, the original reference $z$ and the independent prediction $x$. The total error is $(r-z)+(x-r)$. In Trial 106's forecast norm, propagated release error and evolution error were 11.29% and 13.85% through one period, then 11.36% and 64.94% through eight. Their squared contributions and cross term accounted for 2.89%, 94.47% and 2.64% of the eight-period squared error. Independent evolution explains most of the later discrepancy.

Retain the first $K$ transverse orders in the ranking $1,3,2,4,6,9,7,8,11,12,10,5$. Order 6 alone carries 1.097% of the initial squared weighted norm. Integrate the retained transverse coordinates together under the common stress, starting from their actual release values. Compare two axial treatments with the same DOP853 tolerances.

- **Dynamic** retains axial displacement and velocity from the release through order $\min(12,2\max j)$ for retained transverse orders $j$, then integrates their equations.
- **Static** reconstructs all 12 axial coordinates as $u_j=D_j[A]/(Hk_j^2/\mu)$ and their velocities by differentiating that expression. This removes independent axial motion.

Fill absent coordinates with zero. Split the eight-period weighted error into retained transverse, omitted transverse and axial components using the same full reference denominator. Their squares add to the total squared state error. Each column reports a norm in percent except elapsed time, measured once for the complete forecast including fitting where applicable.

| Model, $K$ | Release | State at 1 / 8 periods | Retained / omitted / axial at 8 | Velocity at 8 | ms |
|---|---:|---:|---:|---:|---:|
| Linear, 4 | 11.02 | 21.52 / 97.10 | 95.72 / 11.06 / 12.04 | 96.19 | 1.37 |
| Independent waves, 4 | 11.15 | 18.17 / 66.82 | 64.84 / 11.08 / 11.73 | 66.01 | 97.0 |
| Static, 4 | 10.98 | 11.14 / 11.37 | 1.721 / 11.06 / 2.050 | 11.24 | 146 |
| Dynamic, 4 | 10.98 | 11.13 / 11.28 | 1.105 / 11.06 / 1.935 | 11.16 | 3370 |
| Static, 5 | 3.309 | 3.348 / 4.383 | 2.790 / 3.275 / 0.842 | 4.335 | 216 |
| Dynamic, 5 | 3.288 | 3.312 / 3.320 | 0.130 / 3.275 / 0.533 | 3.297 | 4684 |
| Static, 8 | 1.089 | 1.197 / 3.304 | 2.950 / 1.302 / 0.720 | 3.259 | 307 |
| Dynamic, 8 | 1.031 | 1.071 / 1.322 | 0.134 / 1.302 / 0.191 | 1.319 | 4698 |
| Static, 12 | 0.350 | 0.540 / 3.075 | 2.991 / 0 / 0.715 | 3.023 | 408 |
| Dynamic, 12 | 0 | 0 / 0 | 0 / 0 / 0 | 0 | 2888 |

Here the four-wave release norm of 11.15% corresponds to Trial 106's squared error of 1.244%. Evaluate physical energy on every reconstruction using

$$
E=\frac{\mu L}{4}\sum_j(\dot u_j^2+\dot y_j^2+\omega_j^2y_j^2)
+\frac{HL}{2}\left\langle (u_x+y_x^2/2)^2\right\rangle_x .
$$

Initial bias compares the model's starting energy to the reference. Drift measures peak absolute change relative to the model's own starting energy. The four independent waves began 1.216% low and drifted 4.364%. Dynamic runs with four, five and eight orders began 1.205%, 0.1081% and 0.01066% low despite drift below 2e-12%. Static runs drifted 0.0446–0.0465% under this full energy measure. Even retaining every transverse order left about 3% state error with static axial response.

The reordered full dynamic control agreed within 2e-12% over eight periods. The original reference took 2842 ms, less than every reduced dynamic integration here. Coupling reduced the retained-mode error substantially on this release. These finite runs establish neither a uniform residual bound nor an end-to-end speedup.

#### 109. How much does the frequency of axial forcing matter after release?

Repeat Trial 108 at sample 468. Retain the first $m$ axial orders dynamically with their actual release values. For each other axial order $r$, approximate the particular solution by treating the current transverse displacements $y_i$ and velocities $v_i$ as points on linear oscillations. Their products drive the axial oscillator at both difference and sum frequencies. With $g_i=k_i\cos(k_ix)$ and $\alpha_r^2=Hk_r^2/\mu$, define

$$
P^\pm_{rij}=\frac{D_r[H g_i g_j/4]}{\alpha_r^2-(\omega_i\pm\omega_j)^2},
\qquad B_r=P^-_r+P^+_r,\qquad
(C_r)_{ij}=\frac{P^-_{rij}-P^+_{rij}}{\omega_i\omega_j}.
$$

Use all ordered pairs of retained transverse modes. At every force evaluation substitute $u_r=y^\top B_r y+v^\top C_r v$ into the common stress. The transverse motion still evolves nonlinearly. At output use $\dot u_r=2(v^\top B_r y+\dot v^\top C_r v)$ with the actual acceleration from that stress. The approximation discards the independent free oscillation of each reconstructed order and requires nonzero denominators.

Keep all 12 transverse orders to isolate axial error. Use Trial 108's DOP853 settings, unsquared weighted norms and physical energy measures. Times are medians of three warmed eight-period forecasts including reconstruction.

| Axial treatment | Release (%) | State through 1 / 8 periods (%) | Axial part through 8 (%) | Energy bias / drift (%) | ms |
|---|---:|---:|---:|---:|---:|
| Static | 0.350 | 0.540 / 3.075 | 0.715 | −0.00306 / 0.0460 | 409 |
| $m=0$ | 0.01497 | 0.02916 / 0.1318 | 0.03837 | +0.0000487 / 0.00316 | 659 |
| $m=1$ | 0.01007 | 0.01160 / 0.04589 | 0.01430 | +0.00000860 / 0.00497 | 655 |
| $m=2$ | 0.001877 | 0.004639 / 0.03358 | 0.008030 | −0.00000204 / 0.00494 | 996 |
| $m=3$ | 0.000405 | 0.002878 / 0.02205 | 0.005128 | −0.000000640 / 0.00132 | 1464 |

Full integration took 2763 ms. Tightening both tolerances tenfold changed every forecast including the reference by less than $1.2\times10^{-9}$% in weighted norm. With only four, five or eight ranked transverse orders, $m=0$ gave 11.27%, 3.316% and 1.327% eight-period error. The corresponding distances to dynamic solutions with the same transverse truncation were only 0.163%, 0.179% and 0.134%. At those truncations the omitted transverse motion limits the benefit of improving the axial response.

#### 110. Which axial orders need independent dynamics near resonance?

Start from Trial 107's coupled turning points and retain all $N$ transverse orders. Compare Trial 109's particular solution with static reconstruction above the same dynamic cutoff $m$. Here the output derivative uses the linear acceleration $\dot v_i=-\omega_i^2 y_i$ for reconstructed orders. Evaluate products by cosine sums and differences, retaining strain through order $2N$. Use classical RK4 with 16 steps per output interval for orders 1, 2 and 32 for orders 7, 8. Use Trial 107's split reference, output grid and peak weighted norm. Each time covers one compiled integration including output for 100 fundamental periods.

| Pair, $N$ | Reconstruction, $m$ | Initial (%) | Peak through 1 / 10 / 100 periods (%) | Energy drift (%) | ms |
|---|---|---:|---:|---:|---:|
| 1, 2, 16 | Static, 0 | 0.232 | 0.287 / 1.616 / 14.40 | 0.0172 | 407 |
| | Particular, 0 | 0.00674 | 0.01598 / 0.07387 / 0.5532 | 0.00403 | 409 |
| | Particular, 2 | 0.000767 | 0.00212 / 0.01295 / 0.07709 | 0.000655 | 410 |
| | Particular, 3 | 0.000315 | 0.000754 / 0.00507 / 0.02555 | 0.000109 | 412 |
| 7, 8, 24 | Static, 0 | 42.24 | 115.3 / 204.0 / 207.0 | 0.303 | 1972 |
| | Particular, 0 | 7.192 | 12.08 / 82.89 / 195.6 | 3.146 | 1985 |
| | Particular, 1 | 0.000442 | 1.123 / 1.414 / 3.195 | 0.0239 | 1962 |
| | Particular, 2 | 0.000442 | 0.02415 / 0.05636 / 0.5592 | 0.000444 | 1965 |
| | Particular, 3 | 0.000442 | 0.00896 / 0.05253 / 0.5272 | 0.000319 | 1964 |
| | Static, 3 | 0.02624 | 0.118 / 0.857 / 8.820 | 0.00168 | 1972 |
| 7, 8, 32 | Particular, 4 | 0.000442 | 0.01252 / 0.05286 / 0.5286 | 0.000317 | 3768 |

For the high pair at $N=24$, static and particular reconstruction at $m=0$ began with physical energy biases of −14.85% and +5.49%. At $m=1$ the particular bias fell below $2\times10^{-7}$%, yet the peak state error still reached 3.195%. The other transverse orders reached 19.13% of the pair scale against 19.03% in the reference.

A **post hoc** screen for small sum-frequency denominators is

$$
\delta_r=\min_{i+j=r\ \mathrm{or}\ |i-j|=r}
\left|1-\frac{(\omega_i+\omega_j)^2}{\alpha_r^2}\right|,\qquad 1\le i,j\le N.
$$

Among the first five axial orders, $\delta_r<0.1$ selected orders 1 through 2, 3 and 4 at $N=16,24,32$ respectively. At $N=24$ the first three gaps were 0.09850, 0.03174 and 0.08652 for pairs (7, 8), (15, 17) and (21, 24). At $N=32$ the third gap fell to 0.00220 for (22, 25). The screen ignores amplitudes and nonlinear frequency shifts. It gives no error guarantee and misses the improvement from retaining order 3 for the low pair.

Doubling the step changed the listed predictions by at most 0.00875% and the $N=16,24$ references by at most 0.00625%. With every axial order dynamic and 512 RK4 steps per output interval, first-period errors against those references were below 0.000004%. The three reference runs took 2.20, 10.02 and 18.51 s. They used finer steps and a different spatial evaluation, so the timings include more than the effect of axial elimination.

#### 112. How costly is comparable accuracy for the near-resonant pair?

Apply Trial 111's coupled update with four quadrature points and four iterations to Trial 110's pair (7, 8) at $N=24$ for ten periods. Compare with a Python implementation of Trial 107's fourth-order split using the same spatial grid. For the reference use compiled split trajectories $R_b$ at $b$ substeps per output interval and extrapolate $R_{512}+(R_{512}-R_{256})/15$. Its peak weighted difference from DOP853 was $2.59\times10^{-8}$% or less over all ten periods.

Sample 128 intervals per period. Match runs approximately by Trial 107's peak state error through ten periods. Phase error is the largest absolute difference in unwrapped $\arg(\dot y_j+\mathrm i\omega_j y_j)$ across both driven orders and all outputs. Times are medians of three Python runs with OpenBLAS set to one thread, including step setup and output conversion.

| Method | Steps per period | Peak state through 1 / 10 periods (%) | Energy drift (%) | Phase error (rad) | ms |
|---|---:|---:|---:|---:|---:|
| Green | 128 | 0.005244 / 0.05942 | 0.0003624 | 0.000554 | 108 |
| Split | 5376 | 0.005063 / 0.05567 | 0.0001433 | 0.000503 | 1016 |
| Green | 256 | 0.001109 / 0.004592 | 0.00002362 | 0.0000337 | 216 |
| Split | 10112 | 0.000405 / 0.004449 | 0.00001145 | 0.0000402 | 1904 |
| Green | 512 | 0.00003945 / 0.0004168 | 1.46e-6 | 2.13e-6 | 431 |
| Split | 18304 | 0.00003770 / 0.0004145 | 1.07e-6 | 3.75e-6 | 3452 |

The split runs took 8.0–9.4 times as long and had smaller energy drift in all three comparisons. With only one Picard update at 128 steps per period, Green prediction reached 1.549% state error and 0.512% energy drift. Two updates gave 0.05992% and 0.000934%. On a common coarser grid of 32 outputs per period, four updates at 32, 64 and 128 steps per period gave 7.129%, 0.777% and 0.05839% state error. Analytic axial propagation still needs sufficient resolution of the coupled transverse path. These timings compare two Python implementations on one prepared release and do not establish a production speedup or long-term stability.

#### 113. Does symplecticity resolve the fast axial response?

Repeat Trial 112's prepared pair, grid and error measures. Trials 113–115 use double precision, 128 output intervals per fundamental period $T_0$ and the extrapolated split reference unless specified. Python timings include operator construction, marching and output conversion, with OpenBLAS requested to use one thread. They are medians of three runs unless marked single. Compare times within each run group because repeated controls varied between groups.

For one modal component let $z=v+\mathrm i\Omega q$, $\theta=h\Omega$ and $F$ be the nonlinear acceleration after removing the linear oscillator. Use $s$ Gauss nodes on $[0,1]$ with weights $b_i$ and cardinal polynomials $\ell_i$. Starting with free stages, evaluate $F_i=F(Q_i)$ on the common spatial grid, update all stages together and use the last evaluated forces at the endpoint.

$$
Q_i=\frac{\Im(e_i z)+h\sum_j K_{ij}F_j}{\Omega},
\qquad z^+=e^{\mathrm i\theta}\left(z+h\sum_i b_i\bar e_i F_i\right).
$$

Interaction-picture Gauss uses $e_i=e^{\mathrm i\theta c_i}$ at node $c_i$ and $K_{ij}=\Im(e_i\bar e_j)\int_0^{c_i}\ell_j(t)\,dt$. Projected Green instead averages both the free wave and the causal response against the same tests.

$$
P_i f=b_i^{-1}\int_0^1\ell_i(x)f(x)\,dx,\qquad
e_i=P_i e^{\mathrm i\theta x},\qquad
K_{ij}=P_i\int_0^x\sin(\theta(x-t))\ell_j(t)\,dt .
$$

For potential forces, cancellation of the pairwise terms in the canonical two-form requires the following skew identity for the implicit construction. For projection it follows by exchanging the two integration triangles. For Gauss it follows from the weighted sum of the two transposed integration coefficients being $b_i b_j$.

$$
b_i K_{ij}-b_j K_{ji}=b_i b_j\Im(e_i\bar e_j).
$$

At $h=T_0/128$, $s=8$, maximum residuals were $5.21\times10^{-17}$ and $2.01\times10^{-16}$ or less respectively. Increasing the nested projection rules from 48 to 80 Gauss points changed $e,K$ by at most $1.06\times10^{-13},1.87\times10^{-14}$. For axial orders 15, 16 and 24, the absolute error of $\sum b_i e_i$ against $(e^{\mathrm i\theta}-1)/(\mathrm i\theta)$ was 1.20e-6, 3.16e-6 and 1.03e-3 for interaction Gauss and below 1e-15 for projection. The skew check alone cannot detect this forcing error.

| Method, steps per period / stages / updates | Peak state through 1 / 10 / 100 periods (%) | Energy drift (%) | Phase (rad) | 100 periods (ms) |
|---|---:|---:|---:|---:|
| Trial 112 Green, 128 / 4 / 4 | 0.005244 / 0.05942 / 0.6280 | 0.0003972 | 0.005669 | 2062 |
| Interaction, 128 / 8 / 10 | 0.3776 / 4.303 / 43.33 | 0.008741 | 0.4198 | 2608 |
| Projected, 128 / 8 / 6 | 3.38e-5 / 1.09e-4 / 0.001882 | 9.48e-5 | 2.01e-5 | 1765 |
| Projected, 128 / 8 / 10 | 5.89e-6 / 6.26e-5 / 0.0006192 | 1.51e-11 | 4.00e-8 | 2718 |
| Projected, 256 / 6 / 8 | 2.08e-7 / 2.22e-6 / 2.22e-5 | 1.01e-11 | 3.06e-8 | 3807 |

Finite Picard iteration need not preserve the implicit map's symplecticity. At 128 steps and eight stages, increasing from ten to fourteen updates left both ten-period state errors unchanged to the displayed precision. With six updates and three or four stages, interaction Gauss produced nonfinite results at that step size. The projected kernel stores $2Ns^2$ real entries (24 KiB at eight stages), independent of duration. The 100-period split reference itself drifted by 9.16e-8%. Against projection at 256 / 8 / 10, the last row's phase difference fell to 1.28e-9 rad. Refining that comparison trajectory to 512 / 8 / 10 changed the state by 5.38e-8% and phase by 2.18e-11 rad.

#### 114. Which part of the transverse path needs more resolution?

Represent transverse displacement over a step by $y_j(x)=\Re[e^{\mathrm i\omega_j hx}A_j(x)]$. First fit a complex linear $A_j$ so that displacement and physical velocity match both ends, iterating the right endpoint as in Trial 111. Then test a different construction that integrates the rotating amplitude at interior stages. For transverse nonlinear acceleration $F_j$ use

$$
A_j(x)=\frac{-\mathrm i}{\omega_j}
\left[Y_j(0)+h\sum_i e^{-\mathrm i\omega_j h c_i}F_j(c_i)
\int_0^x\ell_i(t)\,dt\right],
\qquad Y_j(1)=\mathrm i\omega_j e^{\mathrm i\omega_j h} A_j(1).
$$

Start with constant amplitudes, recompute the axial response and transverse forces each iteration, then refresh the axial endpoint. Compare two integrations of the axial drive.

- **Pair expansion.** Multiply the envelopes and their conjugates for $r=i+j$ or $r=|i-j|$ in $1,\ldots,N$. Each signed frequency $\nu=\pm\omega_i\pm\omega_j$ and power $x^d$ contributes Trial 111's moment with $\alpha_r$ replaced by $\alpha_r-\nu$, multiplied by $e^{\mathrm i\nu hx}$. This integrates the assumed trajectory analytically.
- **Sampled drive.** Evaluate $D_r[H y_x^2/2]$ at $q$ shifted Chebyshev extrema, interpolate this force and preintegrate the cardinal functions against the axial propagator with 48 Gauss points. Evaluate the integrated transverse basis in shifted Legendre polynomials. This avoids storing a separate response for every pair.

For four stages the degree-eight pair products use two complex moment arrays totaling $2(s+1)N\,2(N-1)(2s+1)$ complex entries including padding, or 1,589,760 bytes. The sampled kernel uses $(s+1)qN$ complex entries, or 30,720 bytes at $q=16$. Both counts exclude indices, other operators and workspace. With four updates at 128, 256 and 512 steps per period, sampled trajectories at $q=16$ differed from pair integration by at most 2.40e-11% through ten periods.

At 128 steps per period with four stages and updates the linear endpoint fit gave 0.05638% ten-period state error and 0.0001145% energy drift in 688 ms. Trial 112's cubic gave 0.05942% and 0.0003624% in 169 ms in that group. Eight stages and six updates still gave 0.05670% for the linear fit. Integrating the amplitude at four stages with pair expansion gave 0.003357% and 2.87e-5% in a single 2533 ms run. Six updates gave the same state error.

The following separate comparison holds 128 steps, four updates and $q=16$ fixed. The ten-period group used the split reference and timed the cubic control at 207 ms. The 100-period group used Trial 113's projected 256 / 8 / 10 trajectory and timed projected 128 / 8 / 10 at 2508 ms with 0.0006192% state error.

| Stages | State at peak through 10 / 100 periods (%) | Energy drift through 100 (%) | Phase through 100 (rad) | 10 / 100 periods (ms) |
|---:|---:|---:|---:|---:|
| 8 | 2.54e-4 / 0.002355 | 3.48e-9 | 1.39e-7 | 291 / 2562 |
| 12 | 9.33e-8 / 9.63e-7 | 2.72e-9 | 1.42e-9 | 304 / 2524 |
| 16 | 2.48e-8 / 1.42e-7 | 2.72e-9 | 1.42e-9 | 323 / 2298 |

At 16 stages, six updates and $q=32$, the 100-period difference was 5.45e-8% with 1.30e-10% drift in one 4047 ms run. That difference is comparable to the refinement change in Trial 113. Over ten periods the two 16-stage settings differed by only 3.69e-9%, below Trial 112's split versus DOP853 discrepancy. These comparisons limit how finely the errors can be ranked. The cheaper sampled drive retained the improvement from resolving the envelope on this release.

#### 115. What happens when the forcing and axial frequencies coincide?

Freeze the transverse motion to its free rotation within the step. For each retained spatial pair $i\le j$ from Trial 114, multiply the four signed products of $-\mathrm iY_i/(2\omega_i)$ and $-\mathrm iY_j/(2\omega_j)$ or their conjugates by $-H k_r k_i k_j(2-\delta_{ij})/(4\mu)$. For a unit complex drive at signed frequency $\nu$, the contribution at elapsed time $t$ is

$$
G(t)=\int_0^t e^{\mathrm i\alpha_r(t-u)}e^{\mathrm i\nu u}\,du
=t e^{\mathrm i(\alpha_r+\nu)t/2}\operatorname{sinc}((\nu-\alpha_r)t/2),
\quad \operatorname{sinc}(x)=\sin(x)/x,\quad\operatorname{sinc}(0)=1.
$$

At equality the response grows linearly in magnitude. The finite-time integral stays defined even where Trial 109's steady particular solution is singular. For $\alpha_1$, compare with a 60-decimal-digit exponential difference evaluated using expm1 at $t/T_0=1/128,1,10$. Across relative offsets $0,\pm10^{-14},\pm10^{-8},\pm0.1$, peak absolute error divided by $t$ was below 8.25e-14. Direct subtraction of exponentials reached 0.01621 at offset $-10^{-14}$ and gave an undefined quotient at zero. For random initial data (seed 123, unit normal velocities and frequency-scaled displacements), the frozen axial solution differed from DOP853 by less than 8.75e-13 in peak norm divided by peak reference norm over 33 samples through $T_0/32$, both before and after tuning.

Carry $e^{\mathrm i\alpha_r t}Z_r(0)$ separately. For feedback add a cubic Hermite correction to the free transverse path with zero initial displacement and velocity and the current endpoint increments. If the free slope is $p_0$ and its correction is $\delta p$, interpolate only $D_r[H(p_0+\delta p/2)\delta p]$ at Trial 111's seven extrema. Use four Gauss stages and four updates. The frozen kernel stores 420 spatial triples times four signs and five evaluation times, or 134,400 bytes in complex double precision.

| Steps per period | Ten-period state, corrected / cubic (%) | Energy drift, corrected / cubic (%) | Corrected / cubic (ms) |
|---:|---:|---:|---:|
| 128 | 0.08202 / 0.05942 | 0.0001522 / 0.0003624 | 150 / 117 |
| 256 | 0.005870 / 0.004592 | 9.64e-6 / 2.36e-5 | 328 / 260 |
| 512 | 0.0004837 / 0.0004168 | 5.84e-7 / 1.46e-6 | 606 / 451 |

The correction reduced drift but cost more and increased state error. One update at 128 steps gave 1.551% error and 0.5115% drift.

For an exact linear resonance set $H=\mu[(\omega_7+\omega_8)/k_1]^2=18029.959$ N, retaining the original initial displacements and velocities. Compare one period with DOP853 (relative tolerance 2e-12, absolute 2e-18). Corrected errors at 128, 256, 512 and 1024 steps were 0.01227%, 0.002155%, 5.17e-5% and 3.28e-6%. At 512 steps, varying $\alpha_1$ by $\pm10^{-8}$ relative to the sum changed neither the corrected nor the cubic error at three significant figures. At equality the two errors were 5.17e-5% and 4.47e-5%, with drift 9.12e-7% and 6.42e-6% in 102 and 77 ms in the offset sweep. Zeroing the initial axial displacement alone gave 138.4% error and 11.39% peak energy discrepancy relative to the correct start at all three offsets. Regularizing the integral preserves the need for the initial axial state.

#### 116. Can projected waves reproduce the A05 saddle transient?

Take the existing A05 reference soundbox at 48 cells and 1800 Hz cutoff. Use its 42 elastic modes (166.34–1753.80 Hz), zero-frequency vent velocity and one uniform cavity pressure coordinate $p$. Start from rest and drive the vertical saddle trace $a$ with $f(t)=\sin^2(\pi t/\tau)$ N through $\tau=1$ ms, then zero through 16 ms. With dry modal state $z=v+\mathrm i\Omega q$, damping $d$ twice the modal decay rate, and each row $g_j$ equal to port area times pressure mode value times velocity trace, let $c=g_\mathrm{wall}+g_\mathrm{vent}$.

$$
\dot z=\mathrm i\Omega z+af-dv-c^\top p,\qquad
\dot p=cv,\qquad
E=(\|z\|^2+p^2)/2 .
$$

Use Trial 113's projected free wave and endpoint formula. For velocity stages replace the sine kernel by cosine, including the zero-frequency limit for pressure. With $K_m$ now including $h$, eliminate each dry mode using $R_m=(I+d_mK_m)^{-1}K_m$. If $V_m^0$ is the damped stage velocity with external forcing alone, solve for the pressure stages $P$ and recover the coupled velocities.

$$
\left(I+K_p\sum_m c_m^2R_m\right)P
=p(0)\mathbf 1+K_p\sum_m c_m V_m^0,\qquad
V_m=V_m^0-c_mR_mP .
$$

Here $p(0)$ denotes the step's initial pressure coordinate. Increasing the projection quadrature from 24 to 48 points changed the dimensionless moments by at most 6.80e-15 at four stages and 3 kHz. Integrate external work $W$, loss $Q$ and signed port work $W_j$ with the same stage weights using powers $fa^\top v$, $\sum_m d_mv_m^2$ and $p g_j v$. Check $E-W+Q$ and $p^2/2-\sum_j W_j$ against final reference work.

Use DOP853 split at pulse end, with relative tolerance 2e-13 and absolute tolerance 2e-20. Sample at 48 kHz and compare only matching endpoints. The reference peaked at 0.03430 m/s and 16.79 Pa. Final work, loss, wall and vent work were 12.598, 8.846, 1.761 and −1.741 microjoules. Relaxing both tolerances by 100 changed the state by 7.84e-12 in relative norm. Entries below are relative Euclidean errors over time and components, **as fractions**. Ports combine both cumulative work traces.

| Stages | Rate (kHz) | State | Saddle velocity | Pressure | Ports |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.169 | 0.2213 | 0.1972 | 0.07912 |
| 2 | 12 | 2.51e-5 | 2.81e-5 | 1.31e-5 | 5.67e-6 |
| 3 | 6 | 7.17e-6 | 1.04e-5 | 5.79e-7 | 3.76e-7 |
| 3 | 12 | 1.12e-7 | 1.59e-7 | 8.87e-9 | 5.67e-9 |
| 3 | 24 | 1.75e-9 | 2.49e-9 | 1.38e-10 | 8.79e-11 |
| 3 | 48 | 2.74e-11 | 3.89e-11 | 2.16e-12 | 1.39e-12 |
| 4 | 12 | 2.73e-10 | 3.81e-10 | 6.35e-12 | 2.72e-12 |

Across one to four stages and rates doubling from 3 to 48 kHz, peak total and cavity balance residuals were below 1.85e-14 and 9e-16 respectively. Yet at one stage and 3 kHz peak external work error was 7.08% of final reference work. At three stages and 12 kHz it was 5.33e-8 as a fraction. At that setting precomputed gains occupied 11,680 bytes excluding histories and workspace. Two batches of eleven Python runs gave median preparation / loop times of 0.598 / 4.02 and 0.587 / 4.76 ms for the 16 ms transient. The loop stored stages and endpoints. Drive generation, soundbox construction and subsequent work accounting were outside these timings.

Move pulse end to 1.077 ms. At three stages, splitting only the crossing step at the actual end and recomputing both substep operators restored the rapid decrease in state error.

| Rate (kHz) | Unsplit | Split |
|---:|---:|---:|
| 6 | 1.05e-4 | 4.32e-6 |
| 12 | 1.70e-6 | 6.45e-8 |
| 24 | 1.07e-6 | 1.02e-9 |
| 48 | 1.44e-7 | 1.59e-11 |

This test uses production soundbox data in an isolated linear calculation. It checks the integration of that reduced model with a known force transition. It leaves string contact, exterior radiation, measured instrument accuracy and real-time performance untested.

#### 117. Does a hybrid wave step need two different kernels?

Use Trial 112's prepared pair, state and phase measures and 128 intervals per period. Start with free transverse stages. At each update compute the axial force from the current transverse slope, solve the axial stages with Trial 113's projected Green kernel, then use **those new stages** in the transverse force. Advance the transverse stages with interaction-picture Gauss. Refresh the axial force once more before applying the two endpoint formulas. As a control use projection in both directions with the same update order.

The kernels satisfy Trial 113's skew identity separately. For 8, 12, 14 and 16 stages the maximum residual was below 2.01e-16. The finite iteration has its own defect. At release differentiate the 14-stage hybrid map in real and imaginary directions of $z/\sqrt{\Omega}$ with centered differences at $\epsilon$ and $2\epsilon$, extrapolated with weights $4/3,-1/3$. For $\epsilon=10^{-4}$ and two halvings, the largest absolute entry of $J^\top\mathcal J J-\mathcal J$ for map derivative $J$ and canonical form $\mathcal J$ was about 0.00173, 1.82e-7, 6.78e-10 and at most 1.70e-12 after one, three, four and five updates respectively. The coefficient test concerns the implicit equations. It cannot certify the truncated map.

Compare 100 periods against simultaneous projection at 512 steps per period, eight stages and ten updates. Times are Python medians of three including setup and output conversion.

| Kernels and update order | Stages / updates | Peak state (%) | Energy drift (%) | ms |
|---|---:|---:|---:|---:|
| Both projected, simultaneous | 12 / 10 | 1.0764e-7 | 1.00e-11 | 2604 |
| Both projected, axial first | 12 / 4 | 1.6350e-7 | 2.59e-9 | 1252 |
| Both projected, axial first | 12 / 5 | 1.0768e-7 | 1.10e-12 | 1420 |
| Hybrid, axial first | 14 / 5 | 2.0109e-8 | 1.15e-12 | 1511 |

Against DOP853 over ten periods the hybrid with five updates gave 1.61e-7% at 12 stages and 1.87e-9% at 14. Over 100 periods changing the projected reference from 256 to 512 steps changed the state by 5.38e-8%. The control recovered most of the time saving with one kernel family. The smallest differences depend on reference resolution.

#### 118. What does a local refinement test control?

Keep each output interval at $T_0/128$. For levels $i=1,\ldots,8$ take $2^{\lfloor(i-1)/2\rfloor}$ equal substeps with six stages for odd levels and eight for even levels. Use simultaneous projection with two more updates than stages. From the same input $z$ compare adjacent level maps $M_i$ using

$$
\delta_i=\|M_{i+1}(z)-M_i(z)\|_2/S,\qquad
\lambda=\|M_6(z)-z^+\|_2/S .
$$

Use Trial 112's amplitude scale $S$ for the pair and the initial complex state norm for Trial 109's 12-order pluck. Start at level one. Accept the finer result when $\delta_i\le\tau/2$, otherwise reuse it as the next coarse candidate. Stop with failure if the last pair fails. A test at $\tau=10^{-18}$ rejected all seven pairs with final gap 2.58e-16. Resume at the accepted pair next interval, dropping one level after eight consecutive gaps below $0.05\tau$ and resetting the streak. Audit $\lambda$ separately at each accepted input. It estimates local error against a finer numerical solution.

Use the extrapolated split reference for ten pair periods and every fourth reference sample for eight pluck periods. Python times are medians of three including construction of the operators used, excluding the audit.

| Release | $\tau$ (fraction) | Accepted counts by level | Rejected pairs | Peak $\lambda/\tau$ | Peak state (%) | ms |
|---|---:|---|---:|---:|---:|---:|
| Pair | 1e-7 | 1280 at 2 | 0 | 0.0307 | 6.260e-5 | 409 |
| Pair | 4e-8 | 124 at 2, 1156 at 3 | 135 | 0.0408 | 7.950e-6 | 566 |
| Pair | 1e-9 | 75 at 3, 1205 at 4 | 94 | 0.0363 | 6.853e-8 | 905 |
| Pluck | 8e-11 | 764 at 2, 260 at 3 | 33 | 0.00303 | 5.370e-9 | 273 |

At $\tau=10^{-7}$ the pair accumulated 6.26 times the tolerance in state error despite peak energy drift of only 6.24e-12%. Fixed level two gave the identical trajectory in 203 ms. At $4\times10^{-8}$ fixed level three gave 2.22e-6% in 317 ms. On the tight pluck test $\lambda/\delta_i$ reached 1.26. The gap gave useful local guidance without bounding either local or accumulated error.

#### 120. How fast are the isolated string steps at comparable state error?

Return to Trial 112's ten-period pair and extrapolated reference. Time double-precision C++ loops with the same 128 outputs per period, storing displacement and velocity. Use one step per output for Trial 114's sampled envelope with 16 extrema and Trial 113's simultaneous projection. For each select a fourth-order split substep count $b$ giving similar peak state error. Compare a split implementation sharing the new kernels' spatial products (49 samples padded to 52) and the earlier compiled split. Exclude coefficient preparation, warm each method once and report the median of seven runs per method in shuffled rounds (seed 120) for the shared implementation and separate consecutive runs for the earlier split.

| Method, stages / updates | $b$ | Peak state, method / shared split (%) | Energy drift, method / shared split (%) | Loop ms, method / shared split / earlier split |
|---|---:|---:|---:|---:|
| Envelope 4 / 4 | 85 | 0.003357 / 0.003320 | 2.87e-5 / 8.55e-6 | 106.8 / 533.1 / 380.4 |
| Envelope 8 / 4 | 161 | 0.0002540 / 0.0002580 | 9.63e-10 / 6.64e-7 | 137.5 / 999.3 / 712.4 |
| Projected 8 / 6 | 200 | 0.0001089 / 0.0001083 | 9.55e-6 / 2.79e-7 | 96.7 / 1218.8 / 777.2 |
| Projected 8 / 10 | 230 | 6.260e-5 / 6.194e-5 | 5.42e-12 / 1.62e-7 | 176.3 / 1436.1 / 905.5 |

The earlier split was faster in all four groups. Relative to it the measured speedups ranged from 3.56 to 8.03. Matching state alone allows very different drift. For projected 8 / 10 the peak phase error was 3.66e-9 rad versus 5.60e-7 rad with the shared split. Packed coefficients occupied 57,984 bytes versus 23,440, with median preparation over nine builds of 1.73 versus 0.043 ms. All four wave kernels agreed with their Python counterparts within 8.73e-11% in state. These loops omit Trial 119's soundbox and work measurements.

#### 121. Can refinement checks be skipped safely?

Probe Trial 118's adjacent levels on the first interval and every 16 intervals thereafter. Accept at gap $\delta_i\le m\tau$, hold that finer level between probes and start the next probe at the same coarse level. Drop the starting level by one, down to one, if the gap is below $0.1m\tau$. After timing, repeat the comparison against the preceding level and level six at every actual input. Count a missed trigger when an unprobed interval exceeds the original half-tolerance gap, even for $m=0.25$.

| Pair tolerance | Margin $m$ | Missed triggers | Peak $\lambda/\tau$ | Peak state (%) | Python ms |
|---|---:|---:|---:|---:|---:|
| 4e-8 | 0.50 | 260 | 0.0648 | 2.598e-5 | 223 |
| 4e-8 | 0.25 | 37 | 0.0581 | 5.389e-6 | 259 |
| 1e-9 | 0.50 | 260 | 0.1074 | 8.996e-7 | 309 |
| 1e-9 | 0.25 | 68 | 0.1074 | 2.563e-7 | 326 |

In this group checking every interval at $\tau=10^{-9}$ took 568 ms for 6.85e-8% state error. Fixed level four took 309 ms for 2.62e-8%. At half margin the sparse run's peak gap reached $2.63\tau$ despite only 1.15e-12% drift. The pluck at $8\times10^{-11}$ missed 64 triggers at half margin with peak $\lambda/\tau=0.00321$. Across 17 logarithmically spaced pair tolerances from 1e-7 to 1e-11 at half margin, peak $\lambda/\tau$ reached 0.340 for stride 16 and 0.175 for stride 128. Neither sweep exceeded one. The sampled checks still missed decisions and the accumulated error depended on where probes fell.

#### 122. How much of the native speedup comes from updating axial motion first?

Run Trial 117's fully projected control in C++ for 100 pair periods against the same 512 / 8 / 10 reference. Keep 128 steps per period and 12 stages. Compare the simultaneous implementation with a layout separating axial and transverse stage operators. In that layout first delay the axial force by one update in the transverse evaluation and omit the final refresh, reproducing simultaneous iteration. Then use the current force and restore the final refresh. Each variant used 94,848 coefficient bytes. In five shuffled rounds after warmup the median times were as follows.

| Layout and order | Updates | Loop ms |
|---|---:|---:|
| Combined, simultaneous | 10 | 2391.4 |
| Separate, delayed | 10 | 1800.8 |
| Separate, axial first | 5 | 1020.8 |

The delayed and combined runs had zero measured state difference. The layout change alone gave a factor of 1.33. Using five axial-first updates with the refresh gave a further factor of 1.76 against the delayed control.

In a separate seven-round sweep the combined ten-update and axial-first five-update runs gave peak state errors of 1.0751e-7% and 1.0756e-7%, energy drifts of 2.29e-12% and 6.42e-12%, and phase errors of 1.74e-10 and 1.77e-10 rad respectively. Four axial-first updates raised state error to 1.639e-7% and drift to 2.57e-9%. At eight stages both ten simultaneous and five axial-first updates gave 0.0006192% state error. The four eight- and twelve-stage comparisons at those update counts agreed with Python within 9.18e-10%. These results concern one prepared string release and the tested loop layouts. They give no end-to-end audio timing guarantee.

#### 123. What does Trial 119 cost in C++?

Repeat the 8 ms release with the same 68 complex coordinates and four cumulative work channels. Time initialization, stepping and output writes after warmup in 31 shuffled rounds (seed 123). Unless specified otherwise, Trials 123–129 use Trial 119's relative Euclidean errors over matching endpoints as **fractions**. State covers string, soundbox and cavity. Balance is the peak absolute total energy discrepancy including losses, normalized by initial energy for releases and final tip work for picks.

| Rate (kHz) | Stages / updates | State | Pressure | Balance | Median loop ms |
|---|---:|---:|---:|---:|---:|
| 6 | 8 / 8 | 5.58e-6 | 1.25e-8 | 8.73e-9 | 0.615 |
| 12 | 8 / 8 | 3.00e-9 | 4.68e-11 | 6.98e-13 | 1.229 |
| 24 | 4 / 8 | 1.17e-7 | 3.15e-11 | 1.54e-10 | 0.982 |
| 24 | 8 / 2 | 5.26e-4 | 8.37e-3 | 1.32e-5 | 0.609 |
| 24 | 8 / 8 | 2.90e-13 | 1.81e-13 | 8.88e-15 | 2.454 |
| 48 | 8 / 8 | 8.84e-15 | 1.14e-14 | 1.97e-14 | 5.206 |

Across all twelve cases the state and combined work histories agreed with Python within 2.74e-15. At 24 kHz and eight stages, model and coefficients occupied 94,992 bytes. Median coefficient preparation over nine builds took another 4.20 ms. This loop includes neither contact nor exterior radiation.

#### 125. How does the exterior load feed back into a free release?

Return to Trial 119's manufactured release without contact. Use a Delaunay triangulation of the planar A05 outline, interior points and a 26 mm radius vent centred at $(0,-0.072)$ m. Assign triangles by centroid to two uniform ports. Outline / rim counts of 64 / 12 and 128 / 24 with interior pitches 24 and 16 mm gave 180 and 400 panels. Sample the planar boundary element model (BEM) every 30 Hz from 100 through 1000 Hz. Fit the existing passive oscillator model on alternate samples starting at 100 Hz, reserving 130 through 970 Hz at 60 Hz spacing. The 400-panel solve took 1.69 s and fitting 118 oscillator terms took 55 ms.

Assume dry damping is internal. Replace the lumped vent length $2.2+1.7(26)$ mm by $2.2+0.85(26)$ mm, rescaling its cavity coupling by the square root of the old to new length ratio. The exterior supplies the other end correction. Its vent reactance at 130 Hz corresponds to 21.98 mm at 1.204 kg/m³. Convert outward volume flows to mean velocities $u=P\dot y$ using mesh areas. Return $-P^\top F_e$ to the dry coordinates. Add exterior work $\int u^\top F_e\,dt$ to the soundbox outflow and check it against exterior storage plus cumulative radiation loss.

At each update eliminate the linear Gauss stages. Write $F_e=F_0+Zu$ for the stacked stage forces and $u=u_0-TF_e$ for the velocity response including saddle inertia. Precompute the solve with $I+ZT$, of dimension twice the stage count. Reconstruct the exterior stages for energy accounting. Compare with a full-mass DOP853 integration including all oscillator states at Trial 119's tolerances. Use common 24 kHz endpoints and median Python loop times from three runs after warmup.

| Rate (kHz), eight stages / ten updates | State | Wall force | Vent force | Balance | ms |
|---|---:|---:|---:|---:|---:|
| 24 | 2.97e-9 | 1.45e-4 | 2.33e-4 | 1.13e-14 | 177 |
| 48 | 1.20e-9 | 1.23e-5 | 2.51e-5 | 1.81e-14 | 329 |
| 96 | 9.30e-12 | 1.07e-7 | 1.34e-6 | 4.81e-14 | 655 |

At 24 kHz direct iteration took 550 ms with 48 updates for the same rounded force errors. Ten direct updates left 0.389 vent force error. The fine reference delivered 2.74259 microjoules to the exterior, split into 2.61309 lost and 0.12950 stored. Removing feedback while still charging the exterior raised peak pressure from 15.55 to 20.51 Pa and left 0.00679 imbalance. Changing to 180 panels shifted pressure by 0.0151 in relative norm. Integration accuracy alone cannot establish physical accuracy.

#### 126. Can inexpensive indicators detect bad individual steps?

Restart each eight-stage interval from the reference in Trials 123 and 124. Measure endpoint state and pressure errors against their respective peak reference norms. Monitor the norm of the degree-seven Legendre contribution to the forcing increment, the norm of the change in that increment between the last two updates using all degrees, and the corresponding absolute pressure change. Scale by the same peaks and flag when the maximum exceeds tolerance. A second test multiplies the maximum by ten and also flags endpoint crossings of zero penetration or the 40 micrometre transition.

| Case, eight updates | Tolerance | Intervals | Actual state failures | Flags / missed state failures | Second test flags / misses |
|---|---:|---:|---:|---:|---:|
| Release 12 kHz | 1e-9 | 96 | 11 | 93 / 1 | 96 / 0 |
| Pick 6 kHz | 1e-7 | 200 | 113 | 110 / 3 | 146 / 0 |
| Pick 24 kHz | 1e-9 | 800 | 143 | 253 / 3 | 327 / 0 |
| Pick 48 kHz | 1e-9 | 1600 | 1 | 0 / 1 | 267 / 0 |

The second test missed no state or pressure failures in the sampled sweep from 6 to 48 kHz at tolerances $10^{-5},10^{-7},10^{-9},10^{-11}$, including two-update controls at 24 kHz. At 12 kHz on the pick it flagged 111 of 400 intervals at 1e-5 despite zero failures. Computing the three indicators increased median Python time from 572 to 587 ms at 24 kHz with eight updates. The offline audit excludes retries and accumulated error.

#### 127. What does the prescribed pick cost in C++?

Use Trial 124's full trajectory without radiation, including tip interpolation and seven cumulative work channels. Repeat Trial 123's native timing procedure with seed 127, four rates, four or eight stages and 2, 4, 6, 8 or 12 updates.

| Rate (kHz) | Stages / updates | State | Pressure | Balance | Median loop ms |
|---|---:|---:|---:|---:|---:|
| 24 | 4 / 8 | 4.28e-6 | 1.21e-7 | 5.47e-9 | 4.64 |
| 24 | 8 / 8 | 1.35e-8 | 9.29e-8 | 2.98e-9 | 11.06 |
| 48 | 4 / 8 | 3.37e-8 | 8.96e-9 | 5.66e-10 | 8.97 |
| 48 | 8 / 8 | 1.19e-9 | 1.96e-9 | 1.01e-10 | 22.15 |
| 48 | 8 / 12 | 1.19e-9 | 1.95e-9 | 1.01e-10 | 33.31 |

All ten 48 kHz cases agreed with Python within 3.09e-15 in state and combined work. With eight stages, setup took 4.46 ms and the output buffer occupied 1,831,544 bytes. Twelve updates reached 34.31 ms in the slowest round, exceeding the simulated duration before setup. These timings cover one prescribed interaction.

#### 128. Can a passive fit preserve power when wall and vent flows cancel?

On Trial 125's 400-panel holdout, the 118-term fit had maximum relative Frobenius errors of 0.000816 in force impedance and 0.00170 in its real part. Yet equal and opposite volume flows gave relative power error **14.13**. The dominant radiation direction masks errors in the weak direction.

Scale velocities by $S=\operatorname{diag}(100A_w,100A_v)$ with areas in square metres and forces by $S^{-1}$ to preserve work. Write $Z=S^{-1}Z_{\rm force}S^{-1}$ and $R=\Re Z$. At each frequency the largest absolute eigenvalue of $R^{-1/2}\Re(\widehat Z-Z)R^{-1/2}$ gives the worst relative power error over nonzero port directions for positive definite $R$. Fit this entire whitened residual matrix jointly with $\Im(\widehat Z-Z)/\|Z\|_F$ by nonlinear least squares on the original training grid.

Fit an admittance and invert it. With $s=i f/(1000\,{\rm Hz})$, real lower triangular $M,H$, $g=\alpha MM^\top(1,1)^\top$ and $\tau>0$, use

$$
\widehat Z=\left[
\frac{MM^\top}{s}+gg^\top+\frac{sHH^\top}{1+s\tau}
+\sum_j\frac{s v_jv_j^\top}{s^2+d_j^2s+w_j^2}
\right]^{-1}.
$$

The rank-one conductance ties leading low-frequency loss to net flow. Initialize $MM^\top=-0.1\Im[Z(100\,{\rm Hz})^{-1}]$, matching the first diagonal conductance to the real admittance there. Start $H$ with lower entries $(0.35,-0.1,0.2)$, $\sqrt\tau=0.4$, $v_j=(0.5,-0.2)^\top$, $w_j=0.8+0.4j$ from $j=0$ and $d_j=1$. Use a squared relaxation parameter and cap the solve at 800 evaluations with gradient, cost and step tolerances of 1e-11, 1e-11 and 1e-10.

| Added oscillators | Fit ms | Max scaled impedance error | Worst power error | Opposing flow power error |
|---|---:|---:|---:|---:|
| 0 | 6 | 0.00611 | 0.0107 | 0.00264 |
| 1 | 40 | 0.00260 | 0.00226 | 0.000303 |
| 2 | 98 | 0.000168 | 0.0000872 | 0.0000863 |
| 3 | 1007 | 0.00164 | 0.000698 | 0.000301 |

Three oscillators hit the evaluation limit. With two, resampling from 107 through 992 Hz every 15 Hz gave worst power error 9.86e-5. At 25, 50 and 75 Hz the maximum was 8.69e-5. From 1100 through 1600 Hz every 100 Hz it rose to 0.0266. Against 868 panels (256 outline points, 48 rim points, 11 mm pitch) the original holdout gave 0.0282 scaled impedance error and 0.00300 worst power error. The meshes alone differed by 0.0281 and 0.00300 respectively.

Realize the two integrators, two relaxation states and two oscillator pairs in energy coordinates. Eliminate the admittance input using the inverse of $gg^\top+HH^\top/\tau$, restore physical port scaling and convert rates by $2\pi\,1000$ per second. For $\dot x=Ax+Bu$, $F_e=Cx+Du$, require

$$
u^\top F_e=\frac{d}{dt}\frac{x^\top x}{2}+\|Lx+Ju\|^2 .
$$

On the 400-panel fit, maximum absolute entries of $A+A^\top+2L^\top L$, $B-C^\top+2L^\top J$ and $D-J^\top J$ were 7.28e-12, 1.66e-13 and 3.56e-15. The largest pole real part was -4804 per second. Reconstructed force impedance agreed with the inverse formula within 1.07e-14 in maximum absolute entry across the sampled grid.

#### 129. Does the eight-state load close the time-domain energy balance?

Repeat Trial 125's 8 ms free release with Trial 128's eight states initially zero. Include $D$ in the condensed stage impedance and in the endpoint force. The direct term alone had 1.198 times the full force norm in the fine reference. Accumulate the squared loss output at Gauss stages and track endpoint storage independently. The full-mass DOP853 reference took 2.05 s. Relaxing tolerances by 100 changed state by 1.10e-13. Peak cavity pressure was 15.58 Pa and peak wall and vent forces were 0.1204 and 0.01732 N.

| Rate (kHz) / stages, ten updates | State | Wall force | Vent force | Radiation loss | Balance | Python loop ms |
|---|---:|---:|---:|---:|---:|---:|
| 24 / 3 | 2.66e-6 | 3.71e-8 | 5.09e-8 | 1.15e-9 | 1.01e-8 | 109 |
| 24 / 4 | 1.17e-7 | 1.54e-9 | 4.90e-10 | 2.64e-11 | 1.54e-10 | 111 |
| 24 / 6 | 1.28e-10 | 1.29e-12 | 2.21e-13 | 9.80e-15 | 1.03e-13 | 126 |
| 24 / 8 | 2.90e-13 | 3.69e-15 | 4.58e-15 | 3.62e-15 | 9.43e-15 | 137 |
| 48 / 8 | 9.80e-15 | 1.19e-14 | 1.31e-14 | 1.82e-14 | 1.91e-14 | 268 |
| 96 / 8 | 1.94e-14 | 1.29e-14 | 1.32e-14 | 1.68e-14 | 4.64e-14 | 542 |

Compare on common 24 kHz endpoints. Lower stage counts used single timings. Eight-stage timings are medians of three after warmup, excluding 4.52–5.09 ms preparation. At 24 kHz and eight stages the exterior balance residual peaked at 2.58e-18 of initial energy. Disabling feedback raised pressure error to 1.261 and total imbalance to 0.00671. Refitting on 180 panels changed pressure by 0.0154 and vent force by 0.0247.

| Fine reference | Exterior work (microjoules) | Radiation loss (microjoules) | Stored (microjoules) |
|---|---:|---:|---:|
| Trial 125 | 2.74259 | 2.61309 | 0.12950 |
| Trial 129 | 2.75276 | 2.72160 | 0.03117 |

Relative to Trial 129, the two reference histories differed by 0.00357 in exterior work, 0.0553 in cumulative loss and 0.309 in storage. Each passive realization balances its own energy. Agreement in work leaves room for different transient partitions.

To isolate the transfer functions, apply both impedances to the same 384-sample, 48 kHz port velocity spectrum from Trial 129, weighting interior one-sided bins by $\sqrt2$. With a rectangular window the relative force difference was 0.00335 over 100–1000 Hz and 0.0311 overall. Frequencies above 1 kHz accounted for 98.86% of squared force difference but only 0.0605% of squared velocity. A Hann window changed the in-band and overall differences to 0.00325 and 0.00377, with 26.04% of squared force difference above 1 kHz. This short periodic-spectrum comparison is sensitive to endpoint leakage. It cannot assign the transient discrepancy uniquely to out-of-band response. Neither radiation test includes pick contact, and neither validates the load against a measured instrument.
