# Coupled evolution

These equations specify candidate methods for the [unified graph](README.md#unified-graph-design). They give checks for selecting an integrator. They do not establish production accuracy or a universal step size.

## Port work

### Distributed contact

The full-spectrum model resolves a physical footprint from geometry, material and load. Record any empirical substitutes. Keep its dimensions independent of the grid. Accept a point idealization only after demonstrating convergence of the required response and work. For interpolation $J$ at quadrature points and area weights $W$, distribute traction by $Q=J^\mathsf T W\mathbf t$. Include imposed velocity work separately.

$$
P_{AB}=\int_{\Omega_c(t)}\mathbf t\cdot(\mathbf v_A-\mathbf v_B)\,dA,\qquad
\int_I P_{AB}\,dt+\Delta H_c+D_c=0.
$$

Here traction acts on A and both velocities follow material points. The second equality applies to a passive undriven interface with recoverable storage $H_c$ and nonnegative heat $D_c$. Include independent couple power if present. Track where residual storage goes at separation. Opposing sliding regions may have zero net force and positive heat.

Each patch may simultaneously contain compressed, sticking, slipping and detached regions. Adapt spatial and temporal quadrature to their moving boundaries. Preserve material pairings and history through refinement. Impose [one-way constraints](../core/contact_force.md#interval-loads) over their original intervals. Check reversal, partial slip, grazing, edge separation, repeated opening and closure, remapping, rollback and chunk independence.

### Lumped power pairs

Take power into an element as positive. In one frame the mechanical and acoustic powers (W) are

\[
P_m=F\cdot v+\tau\cdot\omega,\qquad P_a=pU.
\]

Force (N) pairs with velocity (m/s), moment (N m) with angular velocity (rad/s), and pressure (Pa) with signed inward volume flow (m³/s). For a motion map \(v=J\dot q+v_b\), return generalized force \(Q=J^\mathsf T F\). Then \(F\cdot v=Q\cdot\dot q+F\cdot v_b\). Charge the extra term to the drive moving the reference or contact location. Sum distributed work with the same spatial weights in both directions. Ideal connection powers cancel. A compliant or lossy connection owns its storage or dissipation.

For each trial interval audit the residual in joules,

\[
r=\Delta H+D+E_{\rm out}-W_{\rm ext}.
\]

Include kinetic, elastic, cavity and recoverable contact storage in \(H\), irreversible internal loss in \(D\), net exported energy in \(E_{\rm out}\) and prescribed work in \(W_{\rm ext}\). Count radiation once across the chosen boundary. Remove equivalent radiation damping when attaching the same explicit load. Receiver pressure is an observation. Its squared time integral cannot measure total radiated work or fund another drive. For one-way evidence reconcile available mechanical work and assigned acoustic energy separately, exposing any unresolved share.

## Continuous response and separate clocks

For state \(x\) on a fixed linear segment of duration \(h\) seconds, let \(A\) be the state generator and \(G\) map input \(u\) to a state rate. The exact variation of constants formula is

\[
x(t+h)=e^{Ah}x(t)+\int_0^h e^{A(h-s)}G u(t+s)\,ds.
\]

Use the [damped modal solution](physics.md#modal-oscillator) for free motion. With known drive, evaluate the convolution, for example by Gauss quadrature on smooth pieces. In feedback, solve for unknown forces and their simultaneous port responses at the trial nodes. Sparse interpolated past reactions would introduce an unmodelled delay.

```mermaid
flowchart LR
    T[Physical interval] --> N[Common trial nodes]
    N -->|Force distribution| M[Local response nodes]
    M -->|Weighted velocity return| C[Connection laws]
    C -->|Update unknown forces| N
    C -->|Converged| A[Event and energy checks]
    A -->|Recoverable failure| S[Restore and subdivide]
    S --> T
    A -->|Pass| O[State for timed observations]
```

Let \(B\) distribute force samples \(f\) from common nodes to local nodes. Let \(W,W_a\) be positive diagonal quadrature weights in seconds over the same interval, including any time change. Return local velocities \(v\) by

\[
R=W^{-1}B^\mathsf T W_a,\qquad
f^\mathsf T W Rv=(Bf)^\mathsf T W_a v.
\]

The identity follows by cancellation of \(W W^{-1}\). It checks discrete exchange work (J). Independently refine the nodes and compare trajectories and work with a converged coupled reference. If strong feedback fails to converge, subdivide or use a joint implicit solve. At the refinement limit report the unresolved interval and leave it uncommitted.

The standalone native modal response implements free propagation and the exact affine update for each known constant force segment. A trial reads a fixed bank, a fixed port map and a timed modal checkpoint. It returns a new checkpoint, port motion, stored energy and reference pressure. The original checkpoint remains available for retries. At a force discontinuity, evaluate the same checkpoint with the desired one-sided force for acceleration and pressure. The weighted return above is available separately for coupling across clocks. The caller owns the force history and any feedback solve.

Use physical timestamps independently of audio samples and observation windows. To skip ahead, compose forced segments in order and restore and solve through nonlinear events. Pure free propagation requires zero input. Preserve modal and filter state, waves in flight, texture history and Mel windows. A fixed tail cutoff can discard audible pressure even in a linear model. In an A04 stress test with all modal decay times multiplied by 1000, the tail after 500 ms had 49.2% of the five-second modal pressure \(L^2\) norm. This statistic measures pressure error only.

## Unilateral events

For a fixed normal trace \(b^\mathsf T q\) and prescribed approach \(x\), both in metres relative to first touch, set \(e=x-b^\mathsf T q\). For elastic Hertz point contact with \(K\) in N/m\(^{3/2}\) and \([e]_+=\max(e,0)\),

\[
V=\tfrac25 K[e]_+^{5/2},\qquad
F=\partial_e V=K[e]_+^{3/2},\qquad
\dot V+(bF)^\mathsf T\dot q=F\dot x.
\]

Thus prescribed work is \(\int F\dot x\,dt\). For two free bodies return opposite forces through their respective traces. The normal force vanishes on separation. Validate separate laws for faces, edges and flexible tips. Sticking requires zero relative slip and tangential force inside the friction cone. Sliding requires \(F_t\cdot v_{\rm rel}\le0\) with force and relative velocity on the same side. Track recoverable friction memory separately from heat.

Isolate grazing, repeated opening and closure, stick-slip transitions and load changes within a block. If \(|e''|\le A_e\) (m/s²) throughout a smooth interval, the linear interpolation error is bounded by \(A_e s(h-s)/2\le A_e h^2/8\) for \(0\le s\le h\). Same-sign endpoints exclude an interior zero by this test only if both magnitudes exceed that bound. Otherwise bracket with verified bounds or subdivide. Report unresolved events. For a smooth transverse crossing at \(t_c\), try \(t=t_c\pm h\xi^2\) on the loaded side with \(0\le\xi\le1\) and integration weight \(2h\xi\) in increasing time. Sustained compression needs no assumed release time.

### Prescribed contact trial

The standalone trial takes a continuous piecewise affine approach and tangential travel in a fixed frame, with a modal checkpoint at the first knot. The caller supplies the entire motion and calibrated point law. Gaps in capture, moving traces, rigid-body feedback into Newton and friction memory require separate evidence or models.

On each held-force interval the exact modal step gives port travel \(d=d_0+CF\). Iterate the two force components together. Use \(F_n=(V(e_1)-V(e_0))/(e_1-e_0)\) with the derivative at equal arguments. For prescribed tangential travel \(s\), project \((s-d_{0t}-C_{tn}F_n)/C_{tt}\) onto \([-\mu F_n,\mu F_n]\). With zero tangential compliance, use the signed limit for slip and zero at rest. This incremental Coulomb approximation sticks at zero net relative travel and dissipates \(D_t=F_t(s-d_t)\). Compare drive work against port work \(F\cdot d\), contact storage change and slip heat. Check modal work separately using force replay.

For a held modal acceleration input \(u\), the shifted oscillator energy decreases. Thus \(B=\mathrm{hypot}(v_0,\omega q_0-u/\omega)\) bounds speed and \((\omega+2\gamma)B\) bounds acceleration. Sum absolute trace-weighted bounds to test isolation on the trial trajectory. Use a strict monotonicity test for crossings and endpoint touches, splitting at motion knots so a grazing knot appears once between two unloaded intervals. Subdivide uncertain intervals and reject unresolved tangencies, failed feedback or exhausted output capacity without advancing the checkpoint. Crossing brackets and friction increments are limited by the requested event duration. The friction regime describes a whole increment and cannot resolve reversals inside it. Refine both duration limits to check continuous-law accuracy.

At a stationary start, the modal jerk is bounded by \((\omega+2\gamma)^2B\) from differentiating the held-load oscillator equation. A trace-weighted jerk bound times the duration smaller than the absolute initial gap curvature guarantees that curvature keeps its sign. If the initial approach rate is zero or points in the same direction, monotonicity also follows in this case.

## String and tuning work

For a uniform small-deflection string with fixed tension \(T\) (N), transverse displacement \(y\) (m), position \(z\) (m), density \(\rho\) (kg/m³), cross-section \(S\) (m²), bending rigidity \(EI\) (N m²) and distributed drive \(f\) (N/m),

\[
\mu=\rho S,\qquad \mu y_{tt}=Ty_{zz}-EIy_{zzzz}+f.
\]

The flexible fixed-end estimate \(f_1=\sqrt{T/\mu}/(2L)\) in Hz for length \(L\) sets an initial tension. Retain bending dispersion and geometric stretch in the [coupled model](assembly_graph.md#time-domain-string-and-bridge-model). Recompute equilibrium for changed boundaries or peg angle and verify pitch in the coupled response. For take-up \(\ell(\theta)\) (m) and conjugate force \(F_\ell\), power invariance gives \(\tau=F_\ell\,d\ell/d\theta\) for angle \(\theta\) in radians.

## Variational force-gradient splitting

Consider a smooth autonomous conservative segment with fixed constraints already reduced, constant positive definite mass \(M\), canonical momentum \(p=M\dot q\), linear stiffness \(K_0\) and residual shared potential \(W\) (J). Write

\[
H=\tfrac12p^\mathsf T M^{-1}p+\tfrac12q^\mathsf T K_0q+W(q),
\quad F=-\nabla W,\quad J_F=\partial F/\partial q.
\]

Use independent modal coordinates for the linear part. For each modal mass \(m\), undamped angular frequency \(\omega\) (rad/s), \(c=\cos(\omega t)\) and \(s=\sin(\omega t)\), exact propagation and a potential impulse are

\[
R_t(q,p)=(cq+sp/(m\omega),cp-m\omega sq),\qquad
K_t[G](q,p)=(q,p+tG(q)).
\]

At zero frequency use \((q+tp/m,p)\). For a translational mode \(m,q,p,G\) have units kg, m, kg m/s and N. Other coordinates use conjugate units so \(p\,dq\) has units J s. Mass normalization sets modal masses to one in transformed coordinates.

On an exact linear trajectory the Lagrangian is \(\tfrac12\,d(qp)/dt\) per mode. Integrating between \(q,Q\) gives the endpoint action

\[
S_0(q,Q;t)=\sum_i\frac{m_i\omega_i}{2\sin(\omega_i t)}
\left[(q_i^2+Q_i^2)\cos(\omega_i t)-2q_iQ_i\right].
\]

Use \(m_i(Q_i-q_i)^2/(2t)\) for a free mode. At other sine zeros the endpoint representation is singular, but the rotation remains defined. Approximating the remaining action by \(-h[W(q)+W(Q)]/2\) gives \(L_d\) after adding \(S_0\). Endpoint momenta \(p=-D_1L_d,\ P=D_2L_d\) yield a half impulse, exact rotation and half impulse.

For Simpson weights \(1/6,2/3,1/6\), the true midpoint receives \(h^2M^{-1}F/8\) beyond linear motion to second order. The first sixth impulse followed by a half rotation contributes only \(h^2M^{-1}F/12\). Their difference gives the midpoint force correction. Since \(J_F\) is symmetric,

\[
W_*=W-\tfrac{h^2}{48}F^\mathsf T M^{-1}F,\qquad
F_*=-\nabla W_*=F+\tfrac{h^2}{24}J_F M^{-1}F.
\]

Differentiate the total residual potential together so that shared-body cross terms survive. Stationarity in the intermediate configuration \(a\) of

\[
S_0(q,a;h/2)+S_0(a,Q;h/2)
-\tfrac h6[W(q)+W(Q)]-\tfrac{2h}3W_*(a)
\]

gives the middle impulse. Apply the following stages left to right, evaluating forces at the current configuration.

\[
K_{h/6}[F]\ \to\ R_{h/2}\ \to\ K_{2h/3}[F_*]\ \to\ R_{h/2}\ \to\ K_{h/6}[F].
\]

This fourth-order symplectic candidate assumes smooth conservative flow at fixed step. Audit the original \(H\). Account separately for damping, tuning, changing constraints and pick events. A coarse step can still fail. In the dimensionless test \(H=(p_u^2+p_y^2+y^2)/2+8(u+y^2/2)^2\), starting at \(y=0.8\) with all other values zero and running to time 60, a budget of 300 force equivalents gave maximum sampled energy errors of 509% for the fourth-order split and 22.5% for the second-order split, counting one Jacobian-vector product as one force.

Start in FP64. Compare against a joint implicit reference under refinement across amplitudes, events and port loads. Check phase, state, work and stability before selecting a step or reducing precision. Precision alone establishes no reference accuracy.
