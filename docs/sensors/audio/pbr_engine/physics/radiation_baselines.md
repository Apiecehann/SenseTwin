# Radiation baselines and production comparisons

[Radiation experiment index](radiation.md#radiation-experiments)

The table identifies what the solver implements. The measurements below include experimental variants and failed checks. Timings apply to the recorded runs.

| Trials | Implemented mechanism | Scope of the comparison |
|---|---|---|
| [1](radiation_baselines.md#1-retarded-receivers)–4 | [Immersed sheets](radiation.md#immersed-structural-sheets) exchange work on the shared air grid. | The coupled interval failed the impulse check. The fixed screens, passive shell, batched contact and geometry cache are experimental controls. |
| [6](radiation_baselines.md#6-contact-events-and-adaptive-refinement), [10](radiation_baselines.md#10-reconstructing-adaptive-contact-history) | The [contact law](../../../../../sensetwin/sensors/audio/pbr_engine/physics/contact_field/local.py) resolves events. The [adaptive mesh](../../../../../sensetwin/sensors/audio/pbr_engine/physics/contact_field/mesh.py) replays missing material histories. | The affine batch timings do not describe the general event solver. |
| [90](radiation_baselines.md#90-what-can-a-fixed-air-pocket-precompute) | The [vented gap](air_pumping.md) uses midpoint work. | Cached and exact updates test the cost and accuracy of that baseline. |
| [93](radiation_baselines.md#93-how-much-error-remains-after-exact-evolution-of-a-radiation-fit), [99](radiation_baselines.md#99-can-a-passive-fit-resolve-weak-radiation) | The [exterior load](radiation.md#coupled-exterior-load) uses a positive-real fit and midpoint reaction. | Exact evolution and alternative weighting test different errors. A small matrix error can hide weak-channel power error. |
| [106](radiation_baselines.md#106-how-much-of-a-simulated-pluck-do-independent-waves-capture), [111](radiation_baselines.md#111-can-a-step-preserve-the-axial-motion-inherited-at-release) | [Modal propagation](../../../../../sensetwin/sensors/audio/pbr_engine/physics/continuous_string/propagation.py) integrates force histories. | The simulated pluck gives release states. The polynomial updates compare ways to carry axial motion. |
| [119](radiation_baselines.md#119-can-the-nonlinear-string-exchange-work-with-the-a05-soundbox), [124](radiation_baselines.md#124-can-a-prescribed-pick-drive-the-lifted-string) | The [instrument](../../../../../sensetwin/sensors/audio/pbr_engine/physics/continuous_string/instrument.py) couples the lifted string, saddle, soundbox and pick. | The release and prescribed pick use simplified setups. See [the soundbox reference](radiation_string_trials.md#116-can-projected-waves-reproduce-the-a05-saddle-transient) and [the separate exterior test](radiation_string_trials.md#125-how-does-the-exterior-load-feed-back-into-a-free-release). |

## A04 reference and controls

### A04 prescribed replay experiment

Neither solver demonstrated pressure convergence. The first A04 interval (seed 42) failed contact verification with a linear impulse discrepancy of $1.867\times10^{-7}$ N s. The experiment replayed its 129 prescribed normal speeds for 100 steps at 96 kHz with slip impedance fixed at $8\rho c$. The experimental boundary element method (BEM) used fixed synthetic thin screens and BDF2 convolution quadrature. This tests neither closed bodies nor a moving scrape with feedback.

Each entry gives the norm of the difference divided by the finer result's norm over matching times. Fields cover nine probes. Reactions sum impulses by face over each original step.

| Refinement | Pressure | Particle velocity | Reaction |
|---|---:|---:|---:|
| Grid, 100 to 50 mm | 106% | 79.79% | 168.87% |
| Grid, 50 to 25 mm | 91.01% | 90.63% | 108.55% |
| BEM, 86 to 207 pressure jump unknowns | 26.06% | 28.19% | 12.43% |
| BEM, 207 to 387 unknowns | 10.25% | 15.66% | 4.74% |
| BEM, 387 unknowns, halved step with held speeds | 72.897% | 66.47% | 0.866% |

At 100 steps the 25 mm grid received 341.830 pJ of work, with 174.377 pJ of slip loss, 60.502 pJ of numerical dissipation, 0.128 pJ exported and 106.824 pJ stored. Extending the 207-unknown BEM run to 384 steps with zero drive after step 100 gave 198.0312 pJ of work and 195.6762 pJ of slip loss. Independent retarded dipole integration over 512 directions estimated 1.3232 pJ radiated. The remaining 1.0318 pJ is unresolved.

For 100 steps the warm RTX 5070 grid replay at 25 mm took 0.995 s plus 0.047 s for probes. The 387-unknown CPU BEM needed 32.435 s for setup and 0.468 s to cache the response. Its median causal replay took 25.91 ms including probes but excluding the energy ledger. These timings omit contact, which consumed about 95% of five separately profiled coupled steps.

### A04 follow-up trials

These experiments isolate four costs or errors in the same failed interval. Only the contact trial advances coupled mechanics and grid air. The other three prescribe the recorded speeds. All timings are local wall times.

```mermaid
flowchart LR
    C[Contact trial] <--> G[Solid and grid air]
    G -->|Recorded normal speeds| B[Fixed screen replay]
    B -->|Original jumps| R[Retarded receiver trial]
    B -->|Replace load and observer| P[Passive shell trial]
    P --> E[Independent angular energy integral]
    B -->|Reassemble original load at frozen poses| K[Cache trial]
```

#### Reconstructing the comparison

Capture one A04 scrape frame with seed 42. Open the first candidate's first motion interval at refinement level 2 on CUDA. Bisect each 48 kHz interval. Record imposed sheet speed plus the normal trace of the mean of the two solid velocities, using the midpoint pose and opening displacement for each step. Repeat each speed on finer substeps. Use $\rho=1.204$ kg/m³ and $c=343$ m/s. The nine probe positions in millimetres are (495, −69, 55), (495, −69, −45), (495, −69, 155), (595, −69, 105), (495, 158, 55), (505, −249, 55), (505, −249, −45), (375, −249, 115) and (495, −69, 305).

Freeze nine faces at the first sampled positions and normals, using the face axes at 5 ms. At levels $l=0,1,2$ use $m=l+2$. Divide each rectangular span $L$ into $\max(m,\lceil L(1+0.7l)/(22\,\mathrm{mm})\rceil)$ cells. Use a centre and $m$ evenly spaced rings on the disc, $m+1$ on the target, with $6i$ points on ring $i$. For the source, project the disc mesh into its plane and add $m+1$ rings from 38 mm to the source radius with counts increasing from $6m$ to $12m$ in steps of six. Delaunay triangulate each face. Use continuous linear jumps with zero rim values and discard triangles with only rim vertices.

Map gauge speeds to free vertices by locally fitting a plane with weights $(1+(r/w)^2)^{-2}$ for distance $r$ and gauge width $w$. Call this map $B$ and the diagonal lumped areas $A$. For $k=s/c$ solve $(W(k)+kA/8)j=\rho sABv$ for jump $j$. Return impulse $\Delta t B^TAj$, take its dot product with speed for work and charge $\Delta t\,j^TAj/(8\rho c)$ for slip. Use a length $2N$ Fourier contour of radius $10^{-7/(2N)}$ for $N$ steps with BDF2 symbol $s=(3-4z+z^2)/(2\Delta t)$ unless specified.

The original $W$ pairs surface curls and adds $k^2$ times the paired normal basis functions through $e^{-kr}/(4\pi r)$. Quarter each triangle at edge midpoints and sample child centroids. Within 1.6 square roots of the source child area, integrate the radial kernel analytically from the projected target to each edge and use eight Gauss points along each edge. Average both integration orders. Original probes use the dipole kernel and its negative gradient divided by $\rho s$ at three permutations of barycentric coordinates $(2/3,1/6,1/6)$. Endpoint estimates extrapolate the current and previous midpoint fields with weights 1.5 and −0.5.

#### 1. Retarded receivers

**Core Idea.** Separate propagation error from load error by keeping the solved jumps and integrating each delayed arrival over the receiver interval.

Hold each jump constant from its left edge with zero prehistory. For distance $r$, direction $h$ from source to probe and source normal $n$, integrate $(n\cdot h)(j+(r/c)\dot j)/(4\pi r^2)$ at time $t-r/c$. Obtain particle velocity from the negative pressure gradient integrated in time and divided by density. Cache sparse delay bins with fractional offsets, using jump primitives to difference interval boundaries exactly in time. Use 24 by 24 Gauss points per triangle under the square-to-triangle map $(a,(1-a)b,(1-a)(1-b))$.

Average all substeps into the same 100 original intervals before taking norms. The CQ comparison uses midpoint samples. The endpoint results above answer a different question.

| Comparison | Pressure | Particle velocity |
|---|---:|---:|
| 387 unknowns, 96 to 192 kHz, original CQ | 68.223% | 61.763% |
| Same pair, retarded | 8.989% | 10.638% |
| 207 unknowns, 96 to 192 kHz, retarded | 8.700% | 10.907% |
| 207 unknowns, 192 to 384 kHz, retarded | 6.322% | 6.928% |
| 207 to 387 unknowns at 96 kHz, retarded | 8.923% | 12.156% |

At 387 unknowns, increasing the triangle rule from 16 to 24 points per axis changed both fields by less than 1% at either rate. Repeating identical jumps at double rate with a 12 by 12 rule reproduced combined interval averages within $2.2\times10^{-14}$ relative error. Solving again changed the averaged jumps by 1.14% relative to the coarse history. Work and slip stayed unchanged by observation at 220.850 and 125.305 pJ for 96 kHz, 220.851 and 125.510 pJ for 192 kHz. CPU setup at 96 kHz took 7.495 s and the median of seven batch observations took 19.28 ms. Keep the interval integral as a diagnostic. Both spatial and temporal sensitivity remain.

#### 2. Passive shell load

**Core Idea.** Give each quadrature dipole a finite spherical shell so that emission and reception use the same spatial average. This makes the radiation term a sum of squared amplitudes.

Use the four child centroids with area-weighted linear basis values. Retain a positive static matrix $S$ by extrapolating the original slip-free matrix as $(4W(h)-W(2h))/3$ at $h=10^{-3}$ m⁻¹ with 12 edge points and reach 2. For separated components without overlapping shells use the point dipole static interaction across components. Check the resulting matrix by Cholesky factorization. Add the normal-projected Hessian of the twice shell-averaged Green function minus its static limit, including overlapping pairs. The relative offset of two uniform radius-$a$ shell samples has isotropic direction and length density $r/(2a^2)$ on $[0,2a]$. The diagonal dynamic term is $k(1-e^{-2ak})/(24\pi a^2)$ before area weighting. Outside each shell multiply the centroid probe transfer by $\sinh(ka)/(ka)$.

For spatial wave vector $\xi$, subtracting the static Hessian and dividing by $k$ leaves the longitudinal projector $\xi\xi^T/|\xi|^2$ times $\mathrm{sinc}^2(a|\xi|)\,k/(|\xi|^2+k^2)$ with $\mathrm{sinc}(x)=\sin(x)/x$. The scalar rational factor is the mean of $1/(k\pm i|\xi|)$, each with positive real part for $\Re k>0$. Identical projection on both sides preserves positivity, and $S/k$ adds passive storage. At 207 unknowns the area-normalized real part of the original slip-free $W/k$ had 2, 14, 1 and 0 negative eigenvalues at BDF2 frequencies of 4, 8, 12 and 16 kHz. The 2 mm shells had zero in each check.

For an independent energy check use trapezoidal CQ at 207 unknowns and 2 mm radius. Drive for the original interval then prescribe zero speed through 4 ms. Subtract slip and static storage $q^TSq/(2\rho)$ with $q=\Delta t\sum j$ from work. Transform the zero-extended jumps at midpoint angles $\theta$ on $(0,\pi)$ and use the trapezoidal frequency warp $\kappa=2\tan(\theta/2)/(c\Delta t)$. For each Fibonacci sphere direction $d$, sum the transformed area-weighted jumps times $(n\cdot d)e^{i\kappa x\cdot d}\sin(a\kappa)/(4\pi a)$ over centroid positions $x$. Multiply the mean squared magnitude over angles and directions by $4\pi\Delta t/(\rho c)$.

| Steps | Work (pJ) | Slip (pJ) | Static (pJ) | Dynamic remainder (pJ) | Angular integral (pJ) |
|---|---:|---:|---:|---:|---:|
| 384 | 197.994389 | 196.561480 | 0.002389 | 1.430520 | 1.430433 |
| 768 | 197.988042 | 196.562545 | 0.002394 | 1.423103 | 1.425042 |

At 512 directions and 2,048 angles the differences were −0.0061% and +0.136%. Smaller 128 by 512 and 256 by 1,024 rules gave 1.426094 and 1.442208 pJ for 384 steps. Agreement is nonmonotonic. This estimates eventual radiation from the truncated jump history on warped time. It cannot measure how much had escaped by 4 ms or settle the earlier BDF2 balance.

| BDF2 comparison over the driven interval | Endpoint pressure | Endpoint velocity | Face impulses | All gauge impulses |
|---|---:|---:|---:|---:|
| 2 mm, 207 to 387 unknowns | 8.50% | 9.53% | 4.80% | 11.96% |
| 2 mm, 207 unknowns, 96 to 192 kHz | 71.25% | 63.48% | 0.66% | 0.78% |
| 2 mm versus original at 207 unknowns | 13.71% | 15.42% | 4.23% | 4.30% |
| 0.04 mm versus original at 207 unknowns | 53.78% | 47.47% | 48.16% | 49.64% |

For the 2 mm BDF2 runs at 207 and 387 unknowns, three CPU workers took 9.032 and 29.615 s for setup. Response compilation added 0.215 and 0.598 s. Median causal replay over 15 runs took 31.42 and 50.84 ms. Keep the passivity construction for further tests. Shrinking the radius at fixed quadrature changes the self interaction substantially. Joint radius, spatial and time refinement is still needed.

#### 3. Coupled contact cost

**Core Idea.** Batch contact points that stay compressed and stick throughout a panel, while retaining the original mesh decisions and energy checks.

Cache local geometry, motion projections and reference offsets for unchanged sample locations. Form affine stress increments from endpoint motion and projected solid displacement, carrying previous shear stress. Require consistent opening normal stress, positive compression and strict friction bounds along both axes at both ends. Fall back to the original contact step on an event or missing sample. Evaluate force, moment, generalized load and power at two Gauss times in double precision, either serially or with one CUDA thread per point in one block per batch. Return the samples to the original host refinement and storage checks.

| Implementation | Contact within 100 steps | Coupled steps excluding setup and probe reads |
|---|---:|---:|
| Original | 81.857 s | 84.857 s |
| Native serial CPU contact | 3.266 s | 5.745 s |
| RTX 5070 contact | 4.905 s | 7.958 s |

All runs used CUDA grid air. Across 300 contact evaluations the native paths made 900 calls with no fallback. The calls alone took 0.080 s on CPU and 0.521 s on CUDA including 648 MB of transfers. The two native runs produced identical saved arrays. Against the original, maximum absolute differences were $2.26\times10^{-16}$ Pa in pressure or less and below $2.44\times10^{-19}$ N s in linear contact impulse.

The contact totals in pJ were +78.641 modal work, −74,086.705 imposed work, zero heat and +74,008.064 stored energy change. The absolute balance residual stayed below $1.24\times10^{-18}$ J. Imposed motion supplied 341.8794 pJ. Multiplying the same impulses by the normal trace of solid velocity adds −0.0496 pJ, giving the 341.830 pJ of total sheet work reported above. Slip consumed 174.377 pJ, air loss 60.502 pJ and export 0.128 pJ. All three runs still failed the same $1.867\times10^{-7}$ N s impulse check. Prefer the serial batch for this sticking case. No sliding, separation or fallback performance was demonstrated.

#### 4. Reusing fixed geometry

**Core Idea.** Rigid motion preserves within-face distances and relative normals in a frozen solve. Rebuild interactions between faces whose relative pose changes and update receiver transfers separately.

Fit a proper rigid transform per screen from first to last sampled gauges by centred least squares. Move the opening mesh and normals without remeshing. At 207 unknowns and 101 complex BDF2 samples cache nine diagonal blocks including slip. Assemble the 36 unordered cross pairs with near corrections in both directions and fill the opposite blocks by transpose. Recombine, factor the full system and compile impulse and probe responses by solving for each gauge input and inverse transforming. Compare against full assembly at the same frozen endpoint.

| Operation | CPU time |
|---|---:|
| Full boundary assembly | 8.692 s |
| Self blocks, 22,544,816 bytes | 2.580 s |
| All cross pairs | 5.321 s |
| Recombine, probe transfer, LU, batch solve | 0.033, 0.106, 0.091, 0.013 s |
| Response compilation, causal replay | 0.211, 0.0254 s |

Relative differences from full assembly were $3.62\times10^{-13}$ for pressure, $3.66\times10^{-13}$ for particle velocity and $5.46\times10^{-13}$ for gauge impulses. Both gave 197.203624425 pJ work and 112.273870119 pJ slip. Moving from opening to endpoint changed those three observables by 0.241%, 0.351% and 0.614% relative to opening. The largest measured disc displacement was only 1.646 µm.

With only the disc moved, eight cross pairs took 1.227 s versus 8.131 s for full assembly, plus 0.185 s for recombination through solve. Shifting probes 10 mm along positive x took 0.0614 s for transfer and 0.0105 s for solve versus 8.225 s for full setup. Pressure changed 35.4% while impulses and work stayed identical.

Concurrent self and cross assembly with two and three workers took 7.098 s versus 7.902 s sequentially with five workers per phase. A preliminary run reversed the result at 9.319 versus 9.137 s. Preparing a hypothetical disc return in the background took 1.376 s overall. Replay covered only 0.034 s, leaving 1.342 s waiting.

Reuse blocks for repeated frozen configurations and receiver changes. The source mesh follows the opening disc footprint. A moving solve would need to resolve the changing gap and evaluate interactions between emission and reception poses even on the same body. These timings establish neither moving-history accuracy nor real-time scheduling.

#### 6. Contact events and adaptive refinement

**Core Idea.** Split each affine contact trajectory at touch, release and each axis's friction limit. Batch two Gauss evaluations per compressed segment on the CPU. Retain host refinement and retry the chart with the original solver for missing history, inconsistent opening pressure or unresolved event spacing.

Use 15 panels of $2^{-16}$ s on a square of side $1/64$ m with 64 accepted cells per panel. Set both stiffnesses to $2^{20}$ Pa/m and friction to $(0.5,0.25)$. Assign one quarter of displacement to modes and the rest to imposed motion. In units of $2^{-16}$ m, use these successive positions.

```text
(0,0,1) (0,0,1) (0,0,-1) (1,1,-1) (2,2,-1) (1.75,1.875,-1)
(.75,.875,-1) (.75,.875,1) (2,2,1) (2,2,0) (4,3,-1) (4,3,0)
(4,3,-1) (5,3.5,-1) (5,3.5,1) (7,5,-1)
```

The path tests interior and endpoint touches, sliding on recontact, separate and simultaneous yield, reversal and sticking. Both solvers matched all 384 touches, 2,176 nodes including 1,408 sliding, times, weights, forces, impulses and final stresses. Integrated work differed by at most $3.31\times10^{-24}$ J. Modal and imposed work, heat and storage change were -53.085387, -159.256160, +173.225999 and +39.115548 nJ with zero residual. The batch took 27.792 ms including 6.866 ms for fallback on the first open panel. The original took 806.034 ms.

On the unchanged A04 interval, contact took 2.904 s of 4.849 s coupled time excluding setup and probes. The 900 native calls took 0.1385 s with no fallback. Trial 3's energy totals and failed impulse check persisted.

For a stress test, hold settled modal displacement fixed on A04 chart (69, 27). Add translations at successive 96 kHz boundaries in units of (1.734296, 1.734296, 0.222346) mm, using peak opening compression for the normal unit and its first-axis yield displacement for both tangential units.

```text
(0,0,0) (2,0,0) (3,2,0) (2,1,0) (-2,-2,0)
(-2,-2,2) (-2,-2,3) (-2,-2,-1) (0,1,-1)
```

Both runs matched exactly across 25,952 accepted cell intervals, 123,546 nodes including 82,210 sliding, and 3,392 touches. With zero modal work, imposed work was -21.15696 mJ, heat +15.72007 mJ and storage change +5.43688849 mJ. The largest absolute panel residual was 0.556 nJ against a 1 nJ per-panel tolerance. The signed sum was -1.001 nJ. Refinement requested uncached material coordinates, forcing seven of eight panels back to the original solver. The hybrid took 74.796 s versus 73.130 s originally. Efficient adaptive contact still needs batched history reconstruction at new coordinates.

#### 10. Reconstructing adaptive contact history

**Core Idea.** When refinement introduces material coordinates, reconstruct only their missing histories. Start from known open contact or admissible settled preload and replay prior affine motions in order. Retry ambiguous points individually.

Repeat trial 6's eight-panel translation stress test with a fixed pair and fixed chart bounds. Process up to 512 missing coordinates at once. The 47 batches covered 18,880 missing instances and 102,784 prior evaluations including preload. There were 2,676 current and 7,111 historical point retries. Whole-panel fallback fell from seven panels to zero. In a fresh comparison the original took 100.930 s and the batch version 14.775 s (6.83 times faster), including 0.214 s in 250 native calls.

All 34,592 ordered contact memories agreed exactly, including rejected coarse evaluations. Touch times and flags matched. Maximum differences were $1.74\times10^{-18}$ N in force, $8.48\times10^{-22}$ N s in linear impulse and $1.74\times10^{-18}$ J in integrated work or heat. Trial 6's energy totals and maximum 0.556 nJ panel residual persisted.

The synthetic 15-panel path took 42.235 ms versus 1,070.533 ms originally. On the unchanged 100-step A04 interval, contact took 4.854 s of 6.933 s coupled time, slower than trial 6's 2.904 s of 4.849 s. The impulse check still failed. Keep the existing sticking path for that case. Reconstruct history only for refinement with known initial state and unchanged chart bounds. Changing pairs or bounds remains untested.

**History limit for these trials.** Any prototype whose live storage or per-step work grows with elapsed history is diagnostic only. This rules out retaining the causal pair record in trial 7, replaying arbitrary past contact in trial 10 and extending whole-record convolutions indefinitely.

#### 90. What can a fixed air pocket precompute?

The physics models impose different assumptions on the input between samples. These determine which work integrals can be reused.

| Physics source | Interval model |
|---|---|
| `linear_response` | Fixed modal bank with held port force and timed motion readout |
| `continuous_string/propagation` and `continuous_string/coupled` | Frozen modal propagation with Duhamel integrals of interpolated loads and private contact iterations to resolve motion |
| `cavity_modes` | Rigid-wall modes including static compliance, held patch speeds and mean pressure reaction |
| `shared_air` | Moving pressure and velocity mesh with a CFL check and staged RK4 fluxes |
| `exterior_fit` | Positive-real impedance fit with midpoint reaction, storage and energy export |
| `air_pumping` | Sealed or singly vented pocket with constant compression rate and midpoint work |

For the vented case take density $\rho=1.2$ kg/m³, sound speed $c=340$ m/s, reference volume $V=10^{-6}$ m³, groove length 0.005 m, area $10^{-6}$ m², radius $r=0.001$ m and drag $D=10^7$ Pa s/m³. Use $C=V/(\rho c^2)$, $L=\rho\,\mathrm{length}/\mathrm{area}$, $M=\rho/(4\pi r)$ and $R=cM/r$. Start at pressure 10 Pa with zero plug and reactive flows $q,u$. Let $s$ be opening minus closing volume over duration $h$. Mouth pressure $b$ couples the flows.

$$
C\dot p=s/h-q,\qquad L\dot q=p-Dq-b,\qquad M\dot u=b=R(q-u).
$$

Use $y=(\sqrt C p,\sqrt L q,\sqrt M u,s/\sqrt C)$ and hold the last component fixed. Write $dy/d(t/h)=Ky$. Cache the first three rows of $\exp K$. To integrate work, drag loss and radiation, evolve $y\otimes y$ with $K\otimes I+I\otimes K$ and append three initially zero accumulators with rates $ps,hDq^2,hb^2/R$ in normalized time. The last three rows restricted to the first 16 columns of this 19-dimensional exponential give three quadratic forms. Recover mean mouth pressure from $M\Delta u/h$. Squaring that mean discards within-step variance. The cache uses 480 bytes for 60 doubles per fixed parameter set and duration, excluding setup scratch.

Set $h=1/48000$ s and prescribe 192 closing volumes $V-10^{-10}\sin(2\pi\,760jh)$ m³ from $j=1$. Compare to DOP853 restarted each interval in physical variables with independent work, loss, radiation and pressure integrals, relative tolerance 2e-13 and absolute tolerance 1e-28. Errors are relative time-series Euclidean norms. Local Python timings use medians of seven warmed batches of 50 setups or histories. Cached runs use precomputed strokes and array outputs. Production constructs validated state and pulse objects.

| Method | Pressure error | Radiated energy error per interval, relative norm | Mean mouth pressure error | Setup µs | µs per step |
|---|---:|---:|---:|---:|---:|
| Production midpoint | 0.00318 | 0.00592 | 0.00625 | — | 4.58 |
| Cached midpoint | 0.00318 | 0.00592 | 0.00625 | 38.9 | 2.57 |
| Exponential | 5.14e-15 | 7.84e-13 | 4.41e-14 | 47.1 | 2.64 |

For cached midpoint use $J=(I-K/2)^{-1}$, advance with $2J-I$ and evaluate the three rates at $Jy$. All seven output histories agreed with production to within 4.17e-13 in relative norm. Both production and exponential balanced each step within 6.1e-24 J. The exponential gave total work 3.044e-8 J, drag loss 2.427e-8 J and radiation 1.611e-11 J.

Replace each stroke by two half-duration strokes $s/2\pm10^{-10}$ m³, positive perturbation first. All sampled volumes still match. Against the split DOP853 run the coarse pressure error at original endpoints rose to 26.8% and coarse radiation was 89.44% of the split total. The split exponential matched all seven histories within 8.52e-13 in relative norm. Using $h\bar b^2/R$ with the respective step duration recovered 99.91% of coarse radiation and 99.01% of split radiation. Exact integration for a held rate leaves the unresolved drive history as a separate source of error.

#### 93. How much error remains after exact evolution of a radiation fit?

Use the exterior test pair of independent planar triangular ports. Split the square $[5,7]\times[0,2]$ cm at $z=0$ along the diagonal from $(7,0)$ to $(5,2)$ with upward normals and no side wall. Fit the boundary element method (BEM) force impedance at 16 equally spaced frequencies from 100 to 1000 Hz with lossless source declarations. The production fit gave 118 terms. For each term with frequency $w$, damping $d$ and symmetric residue $B$, evolve

$$
\dot q=wv,\qquad \dot v=u-wq-dv,\qquad
F=Bv,\qquad E=(q^TBq+v^TBv)/2,\qquad
\dot E=u^TF-dv^TBv.
$$

Sum force, storage and radiation over terms. From rest prescribe $u=(\cos\Omega t,\sin\Omega t)$ m/s for 5 ms at $\Omega=2\pi\,900$ rad/s. Append $u/\Omega,\dot u/\Omega^2$ to each term and rotate that pair at $\Omega$. Cache the first two rows of its four-dimensional exponential and two four-by-four quadratic forms for integrated work and radiation using Trial 90's product evolution, contracting port indices with $B$. Mean force follows from $B\Delta q/(wh)$. The 40 doubles per term cost 37,760 bytes per duration and drive frequency, excluding fit and state. Setup took 5.85–6.52 ms after a separate warm BEM and fit run of 62.2 ms.

DOP853 at tolerances $10^{-11},10^{-16}$ gave work 5.396e-6 J, radiation 4.487e-6 J and final storage 9.089e-7 J. Difference successive cumulative impulses $\sum Bq/w$ to obtain interval means. Loosening both tolerances by 100 changed the impulse history by 1.53e-8 relatively and the energy totals by at most 3.20e-10 relatively. Differencing can magnify reference error.

| From rest at 48 kHz | Mean force error | Relative work error | Relative radiation error | ms per 5 ms history |
|---|---:|---:|---:|---:|
| Harmonic exponential | 1.37e-9 | 6.98e-14 | 8.73e-12 | 9.00 |
| Production midpoint with midpoint speed | 1.230 | 0.00239 | 0.00252 | 41.9 |
| Same midpoint in arrays | 1.230 | 0.00239 | 0.00252 | 2.85 |

Times are medians of seven warmed histories with precomputed inputs and include copying the production state for midpoint. All three balanced within 5.52e-14 of work. With the steady harmonic initial state, compare to analytic interval means of the fitted phasor $Z(900)(1,-i)^T$. Force errors fell to 2.03e-14 and 0.00307 for exponential and midpoint respectively. Startup from rest imposes an abrupt change in speed. Even the 2 kHz exponential gave 2.18e-12 force error from rest because it knew the entire prescribed sinusoid inside each interval.

**Fit error survives.** Take the larger peak relative Frobenius error for complex impedance and its real part, flooring each denominator at one millionth of its respective maximum. Training error was 0.00845 and error at integer frequencies from 101 to 999 Hz was 0.00801. Yet for opposed speeds $a=(1,-1)^T$ m/s at 101 Hz, mean power $a^T\Re(Z)a/2$ rose from 4.56e-10 W for BEM to 1.14e-7 W for the fit, a factor of 250.55. The matrix norm masks cancellation in a weakly radiating direction. The time reference tests only the fitted dynamics.

#### 99. Can a passive fit resolve weak radiation?

Use Trial 93's 16 training frequencies and test at every integer Hz from 101 through 999 except training points. Repeat with the corner $(7,2)$ moved to $(8,2)$ cm, then translate that entire enlarged triangle another 20 cm along positive $x$. Fit the inverse of force impedance with $s=if/1000$ for $f$ in Hz and area vector $b$ normalized by the first area.

$$
\widehat Z=Y^{-1},\qquad
Y=M/s+d^2(Mb)(Mb)^T+sK+\frac{sH}{1+s\tau^2}.
$$

Use real lower triangular factors times their transposes for $M,K,H$. With $M$ positive definite, the Hermitian part of $Y$ is positive definite for $\Re s>0$ since each scalar multiplier has nonnegative real part and $1/s$ has positive real part. Inversion preserves this property by congruence with $Y^{-1}$. The rank-one damping term makes the leading low-frequency resistance proportional to $bb^T$, so opposite volume flows cancel at leading order.

For BEM target $Z$, set $R=\Re Z$, $W=R^{-1/2}$ and $\Delta=\widehat Z-Z$. These samples have positive definite $R$. Minimize the sum over training frequencies of

$$
\|W\Re(\Delta)W\|_F^2+\|\Im(\Delta)\|_F^2/\|Z\|_F^2.
$$

Initialize $M=-0.1\Im Z(100)^{-1}$ and $d=\sqrt{(\Re Z(100)^{-1})_{11}}/(Mb)_1$, taking the inverse before the real or imaginary part. Start the lower triangles in row order at $(0.2,0.01,0.2)$ and $(0.6,-0.3,0.5)$ with $\tau=0.4$. Use SciPy least squares with 500 evaluations allowed, gradient and cost tolerances $10^{-11}$ and step tolerance $10^{-10}$.

Report the larger peak relative Frobenius error for impedance and resistance, flooring each denominator at $10^{-6}$ of its band maximum. The all-direction error is the peak absolute eigenvalue of $W\Re(\Delta)W$, the worst relative power error over nonzero velocities. For strong $v=(1,1)$ and weak $v=(1,-b_1/b_2)$ in m/s, compare $v^TRv/2$ against the fit. Each power column gives independent peak absolute error in watts and peak relative error as a fraction.

| Pair | Fit | Matrix error | All directions | Strong W / relative | Weak W / relative | Fit ms |
|---|---|---:|---:|---:|---:|---:|
| Equal | Production | 0.00801 | 250 | 2.82e-7 / 0.00491 | 6.84e-6 / 250 | 55.5 |
| Equal | Inverse | 0.000465 | 0.000215 | 3.75e-7 / 0.000215 | 1.99e-11 / 4.58e-6 | 55.4 |
| Unequal | Production | 0.0133 | 206 | 5.90e-7 / 0.00585 | 4.20e-6 / 206 | 56.2 |
| Unequal | Inverse | 0.000521 | 0.000275 | 6.44e-7 / 0.000236 | 6.98e-11 / 9.91e-6 | 27.7 |
| Separated | Inverse | 0.394 | 0.428 | 4.91e-4 / 0.408 | 4.81e-5 / 0.0471 | 191 |

At 101 Hz the unequal weak target was 7.416e-10 W. Production predicted 1.533e-7 W and the inverse fit predicted 7.416e-10 W. The strong absolute peak increased slightly for both touching pairs. Production rejected the separated fit. The inverse fit retained positive sampled resistance there but missed strong power by up to 41%. Fit times are medians of five warmed fits excluding BEM assembly. This experiment tests frequency response only.

#### 106. How much of a simulated pluck do independent waves capture?

Use the production continuous string solver with the pluck fixture from `tests/sensors/pbr_engine/test_continuous_string.py`, one string, 12 modes per field and pick normal $(0,1)$ to excite only one polarization while the bridge stays still. This is a simulated mechanical release, independent of the A05 wet signal. Use the fixture's 22-point footprint quadrature, 577 samples at 48 kHz, two subdivisions, order six, tolerance $10^{-15}$ and refresh interval 48. Contact changes occurred at 0.25638, 2.41193, 6.55441 and 9.73418 ms. Start separate free runs at samples 116 and 468, the first zero-force samples after each separation. The earlier forecast deliberately excludes subsequent contact.

For modal state $z=(q,v)$ including axial and excited transverse motion, let $Wz=(\nu q,v)$ with each displacement weighted by its linear angular frequency. The quadratic proxy $\mu L\|Wz\|^2/4$ omits nonlinear strain terms. At sample 468 it gave 0.014152187 J against physical energy 0.014152290 J. At sample 116 it gave 0.014131902 J against the same physical energy. Doubling subdivisions changed either release by less than 6e-12 m/s in weighted norm.

Rank transverse orders by $\nu_j a_j$, with $a_j=\sqrt{q_j^2+(v_j/\nu_j)^2}$ and phase $\operatorname{atan2}(-v_j,\nu_j q_j)$. Compare the linear sum with a sum of independent harmonic balance waves. For each order $m$, use Trial 104 with odd transverse and even axial multiples of $m$ through 12, $h=7$ and initial frequency ratio $1+0.0087(ma_m/0.004\,\mathrm m)^2$. Fit log amplitudes and phases jointly by least squares on the weighted release error, solving each wave anew. Forecast against the coupled DOP853 solution from the original release with relative and absolute tolerances $2\times10^{-12}$ and $2\times10^{-18}$.

Report release error as $100\|W(\hat z-z)\|^2/\|Wz\|^2$. Forecast errors use **unsquared** relative Frobenius norms over the next 512 samples, equally spaced through one linear fundamental period, weighting the state by $W$ or comparing velocities alone. Each pair gives linear / independent harmonic balance results.

| Sample | Ranked orders used | Squared release (%) | State forecast (%) | Velocity forecast (%) |
|---:|---|---:|---:|---:|
| 468 | 1 | 56.71 / 56.57 | 76.04 / 75.82 | 75.53 / 75.32 |
| 468 | 1, 3 | 26.71 / 26.72 | 54.07 / 53.12 | 52.93 / 52.07 |
| 468 | 1, 3, 2, 4 | 1.213 / 1.244 | 21.52 / 18.17 | 17.69 / 14.27 |
| 116 | 1, 2, 4, 3 | 1.776 / 2.103 | 21.69 / 18.51 | 17.30 / 14.68 |

Raising $h$ to 11 left these errors unchanged at displayed precision. Tightening DOP853 tolerances tenfold changed the state forecast reference by less than 7e-12%. For samples 468 and 116 respectively, four-wave fits took 120 and 646 ms, evaluation took 0.485 and 0.427 ms and integration took 395 and 467 ms. These are medians of three warmed batches of one fit, 100 evaluations or one integration. The earlier fit alone cost more than its reference trajectory.

#### 111. Can a step preserve the axial motion inherited at release?

Keep all 12 modes of each field at both free starts of Trial 106. For a step of length $h$, write $s$ for the fraction of the step elapsed. Interpolate transverse displacement by the cubic Hermite polynomial with endpoint displacements and derivatives in $s$ equal to $h$ times endpoint velocities. The resulting axial drive $D_r[A(s)]=\sum_{k=0}^6 f_{rk}s^k$ is a polynomial of degree at most six. Recover its coefficients from values at $(1+\cos(j\pi/6))/2$ for $j=0,\ldots,6$.

For $Z_r=\dot u_r+\mathrm i\alpha_r u_r$ the Green function gives

$$
Z_r(s)=e^{\mathrm i\alpha_r hs}Z_r(0)+\sum_{k=0}^6 f_{rk}M_{rk}(s),\qquad
M_{rk}(s)=h\int_0^s e^{\mathrm i\alpha_r h(s-t)}t^k\,dt
=\frac{h s^{k+1}}{k+1}\,{}_1F_1(1;k+2;\mathrm i\alpha_r hs).
$$

The first term carries the axial state across steps. The integral is exact for the interpolated drive and has no pair-frequency denominator. At quarter steps through the endpoint, $M/h$ agreed with 64-point Gauss integration within $2.74\times10^{-11}$ in absolute value for 32 through 512 steps per period in powers of two.

**Prescribed replay** takes transverse endpoints from DOP853. **Coupled prediction** starts each step with the free rotation of $Y_j=\dot y_j+\mathrm i\omega_j y_j$ as its endpoint guess. Rebuild the cubic, evaluate $Z$ and update the endpoint by four-point Gauss–Legendre quadrature of

$$
Y_j(1)=e^{\mathrm i\omega_j h}Y_j(0)+h\int_0^1 e^{\mathrm i\omega_j h(1-s)}D_j[(Hu_x+A)y_x](s)\,ds .
$$

Perform four Picard updates and recompute the axial endpoint from the last cubic. Compare with Trial 108's reference and eight-period weighted norm. Replay uses step endpoints only. For prediction also evaluate the cubic, its derivative and the axial integral at 512 intervals per period. Each pair gives sample 468 / sample 116. Times are single Python runs for prediction plus separate dense evaluation.

| Steps per period | Replay at endpoints (%) | Prediction at endpoints (%) | Dense prediction (%) | Dense energy drift (%) | Prediction + dense (ms) |
|---:|---:|---:|---:|---:|---|
| 64 | 0.001866 / 0.002236 | 0.02588 / 0.03387 | 0.03040 / 0.03885 | 0.01010 / 0.01241 | 39 + 5 / 37 + 4 |
| 128 | 0.000520 / 0.000618 | 0.001766 / 0.002319 | 0.002610 / 0.003256 | 0.001147 / 0.001380 | 75 + 5 / 72 + 8 |
| 256 | 7.58e-6 / 8.10e-6 | 0.0001061 / 0.0001401 | 0.0001069 / 0.0001413 | 1.04e-5 / 1.33e-5 | 151 + 8 / 146 + 7 |
| 512 | 5.86e-7 / 5.79e-7 | 6.65e-6 / 8.78e-6 | 6.65e-6 / 8.78e-6 | 1.49e-8 / 2.92e-8 | 299 + 0 / 307 + 0 |

At 512 steps the endpoints already cover the dense grid. DOP853 took 2803 / 2731 ms. At 64 steps the endpoint energy drift was only 0.0000621 / 0.0000871%. Increasing to eight quadrature points and six updates left dense prediction errors at 0.03074 / 0.03960%. The intermediate trajectory matters even when the endpoint iteration has nearly settled.

Replace only the initial axial state at 512 steps per period. Zeroing it gave 0.9027 / 8.201% replay error and 0.9019 / 8.198% prediction error. Trial 108's static displacement and velocity gave 0.3490 / 0.09138% and 0.3485 / 0.09129% respectively. With zero initialization the physical energy began −0.00464 / +0.659% away from the reference, then drifted by less than 0.0000004% in prediction. Accurate integration can perpetuate an incorrect release.

#### 119. Can the nonlinear string exchange work with the A05 soundbox?

Join Trial 116's dry modes, vent and pressure to a string with the A05 material constants, length 0.337009 m and tension 34.3007 N for 440 Hz. Use 12 mass-normalized sine modes per direction and 25 midpoint samples for strain. Manufacture a release from rest with transverse sine amplitudes 2 mm and 0.25 mm in orders one and three, all other displacements and pressure zero. Integrate 8 ms. This initial condition bypasses contact.

Let $q$ collect string modes, $y$ the dry coordinates and $s=Ay$ the axial and vertical saddle displacements from the first port in the zero-angle node frame. Add the linear lift $xs/L$ to the string. With $m=\mu L$, the lift contributes both a cross term and its own kinetic energy. Use one copy of the column below in each diagonal block of $U$.

$$
U_j=\sqrt{2m}\frac{(-1)^{j+1}}{j\pi},\qquad
K_s=\tfrac12\|\dot q\|^2+\dot q^\top U\dot s+\tfrac m6\|\dot s\|^2,\qquad
D=\tfrac m3 I-U^\top U .
$$

For lifted slopes $a,b$ use axial strain $a+b^2/2$, tension energy $TL\langle b^2\rangle/2$ and the usual bending energy. Let $r,e$ be the negative gradients of string potential with respect to $q,s$ independently, and $f=-\Omega^2 y-d\dot y-c^\top p$ the dry acceleration before saddle loading. Eliminate acceleration from the saddle reaction $F$ at every stage.

$$
(I+DAA^\top)F=e-U^\top r-DAf,\qquad
\ddot y=f+A^\top F,\quad
\ddot q=r-UA\ddot y,\quad \dot p=c\dot y .
$$

Use projected complex waves for displacement and velocity with 32-point nested Gauss integration, subtracting the free oscillator acceleration from each full acceleration to obtain its forcing. At the last force evaluation integrate saddle power $F^\top A\dot y$, loss and both port powers as in Trial 116. Denote cumulative values by $W,Q,W_w,W_v$. Check the three balances $E_s+W=E_0$, $E_b+Q+W_w+W_v=W$ and $p^2/2=W_w+W_v$.

Independently integrate the full mass matrix with off-diagonal block $UA$ and dry block $I+(m/3)A^\top A$ using DOP853 at relative and absolute tolerances 2e-13 and 2e-21. Relaxing both by 100 changed the sampled state by 1.06e-13 in relative norm. Initial energy was 1.14946 mJ. Final saddle work, loss, wall work and vent work were 48.7345, 14.9467, 0.68362 and -0.67553 microjoules. Peak vertical speed and pressure were 0.03036 m/s and 19.91 Pa.

Compare matching endpoints of the 48 kHz reference with eight updates. Errors are relative Euclidean **fractions** over components and time. Balance is peak absolute total energy plus loss discrepancy divided by $E_0$. Python loop medians of three include work sampling and exclude preparation.

| Rate (kHz) / stages | State | Saddle velocity | Pressure | Balance | ms |
|---|---:|---:|---:|---:|---:|
| 6 / 4 | 2.28e-4 | 2.90e-5 | 3.29e-7 | 7.95e-6 | 17.7 |
| 6 / 8 | 5.58e-6 | 4.90e-7 | 1.25e-8 | 8.73e-9 | 21.0 |
| 12 / 8 | 3.00e-9 | 1.58e-10 | 4.68e-11 | 7.00e-13 | 42.8 |
| 24 / 8 | 2.90e-13 | 5.33e-14 | 1.81e-13 | 9.33e-15 | 81.8 |

At 24 kHz and eight stages the three balance residuals divided by $E_0$ peaked at 9.43e-15, 1.24e-16 and 6.89e-17. Two updates left 0.00837 relative pressure error. Driving the saddle from a fixed-end string while suppressing return motion gave 0.0435 total imbalance. Keeping pressure evolution but removing pressure reaction gave 1.006 relative pressure error and 0.000917 total imbalance. These controls isolate numerical convergence and reciprocal work in a reduced model. Exterior radiation and measured instrument response remain untested.

#### 124. Can a prescribed pick drive the lifted string?

Start Trial 119's model at zero without exterior radiation. Linearly interpolate zero-based tip samples 1128 through 1136 from the seed42 fixture at 240 Hz, giving 33.33 ms. Evaluate the lifted axial and vertical displacement at $9L/13$ with zero lateral displacement. Compute contact in three dimensions and return the two active force components through the transpose of that displacement map, including the saddle lift. The tip trajectory stays prescribed.

Use a 1.33 mm contact radius. For positive penetration $\delta$, elastic force is $360\delta^2/(2h)$ up to $h=40$ micrometres and $360(\delta-h/2)$ thereafter in SI units. Multiply by $\max(0,1+c v_n)$ with closing speed $v_n$ and $c=1$ s/m. Oppose tangential relative velocity $v_t$ with 0.14 times this normal load times $v_t/\sqrt{0.05^2+\|v_t\|^2}$ in SI units. Include the integral of the elastic law as stored energy and track damping and slip separately.

Restart Trial 119's full-mass DOP853 reference at each tip velocity change. Contact began at 2.981325 ms and ended at 22.935919 ms. Relaxing both tolerances by 100 changed state by 5.89e-13. Peak sampled penetration and pressure were 0.381 mm and 0.399 Pa. Of 26.32047 microjoules supplied by the tip, damping and slip consumed 1.94229 and 24.34411 respectively. Only 0.01207 microjoules crossed the saddle.

| Rate (kHz) / updates at eight stages | State | Pressure | Balance | Exit time error (microseconds) | Median Python ms, three runs |
|---|---:|---:|---:|---:|---:|
| 6 / 8 | 5.76e-4 | 4.19e-3 | 1.48e-4 | -1.347 | 141 |
| 24 / 2 | 2.87e-2 | 5.68e-2 | 0.142 | +0.0286 | 157 |
| 24 / 8 | 1.35e-8 | 9.29e-8 | 2.98e-9 | -0.0906 | 572 |
| 48 / 8 | 1.19e-9 | 1.96e-9 | 1.01e-10 | -0.00634 | 1133 |

Linear interpolation of endpoint gaps alone gave a -0.00634 microsecond exit error on the 48 kHz reference itself. A close exit time also survived the large energy error with two updates.
