# Earlier A04 screen and contact trials

[Radiation experiment index](radiation.md#radiation-experiments)

Start with the [recorded interval and reconstruction](radiation_baselines.md#a04-prescribed-replay-experiment). The original four controls and the event and history baselines in [6](radiation_baselines.md#6-contact-events-and-adaptive-refinement) and [10](radiation_baselines.md#10-reconstructing-adaptive-contact-history) share that topic.

The shifted delays in [Trial 8](radiation_screen_trials.md#8-whole-step-propagation-delays) left negative eigenvalues. Exact time integration in [9](radiation_screen_trials.md#9-exact-interval-integration-of-the-shell-load) still left a spatial error. Use [11](radiation_screen_trials.md#11-integrating-linear-jumps-on-nearby-triangles)–12 for triangle integration and [15](radiation_screen_trials.md#15-retaining-the-emitting-pose-in-a-moving-disc-load)–20 for motion and rim effects. The [coupled scrape](radiation.md#171-does-a-coupled-a04-scrape-survive-time-refinement) tests feedback beyond the prescribed replay.

For contact, the reset in [13](radiation_screen_trials.md#13-shortening-contact-history-after-separation-or-sliding) still permits linearly growing history. The fixed set in [14](radiation_screen_trials.md#14-advancing-a-fixed-set-of-material-points) lacks a coverage guarantee. Follow [21](radiation_screen_trials.md#21-relaxation-between-reversals)–23 into the [distributed history trials](radiation_contact_trials.md).

#### 5. Fourier integration over panels

**Core Idea.** Integrate each linear triangle basis exactly against plane waves. Sum squared amplitudes with positive weights to preserve passivity without choosing a shell radius.

**Reject this quadrature for propagation.** Isolate the disc and target on the level 1 mesh. Apply a unit jump on all free disc vertices and sum the target response of $W/k$ over 120 BDF2 steps at 96 kHz. The minimum flight time is 28.54 steps. With 480 radial samples and seed 17, the early response can dominate even though the energy balance closes.

| Angular directions | Norm of first 16 samples divided by full norm | Peak index from zero |
|---|---:|---:|
| Original spatial kernel | $5.22\times10^{-8}$ | 59 |
| 4,096 | 60.76% | 0 |
| 8,192 | 25.60% | 0 |
| 32,768 | 2.326% | 58 |

Use the extrapolated static matrix $S$ from trial 2 across all components, before shell corrections. For unit direction $d$ and radial wavenumber $q$, integrate $(n\cdot d)e^{iqd\cdot x}$ against each basis. Form $G_q$ from the angular mean of the real and imaginary Gram matrices summed together, weighted by $q^2\,dq/(2\pi^2)$. Set $W=S+\sum_q G_q k^2/(q^2+k^2)$.

Use midpoint spacing 2 per metre up to 640 per metre, then 160 midpoint samples of $q=640/u$ on $0<u<1$ with Jacobian $640/u^2$. Split Fibonacci hemisphere samples equally between uniform directions and caps shared across distinct normals. For $b=(0.004\,\mathrm m\,q)^2$, map a uniform midpoint $z$ to $1-\cos\theta=z/(1+b(1-z))$. Weight by reciprocal mixture density and randomize azimuth per radius and cap with the seed incremented by each eight-radius batch's starting index. The 4 mm scale controls sampling only.

| BDF2 comparison from 207 unknowns, 4,096 directions, seed 7 | Endpoint pressure | Endpoint velocity | Face impulses | Gauge impulses |
|---|---:|---:|---:|---:|
| 8,192 directions, seed 17 | 0.406% | 0.321% | 0.117% | 0.198% |
| 640 tail samples | 0.446% | 0.318% | 0.061% | 0.186% |
| 387 unknowns | 8.758% | 10.523% | 4.713% | 11.921% |
| 96 to 192 kHz | 72.145% | 64.707% | 0.740% | 0.971% |

For the last two rows, trial 1's receiver averages with a 16 by 16 rule differed by 8.753% and 6.306% in pressure, 9.666% and 6.843% in velocity. Agreement on the driven record can hide errors between isolated screens.

| Unknowns and directions | CPU static | RTX 5070 Grams including transfer | CPU contour, probes and LU | Compile | Median of 15 replays |
|---|---:|---:|---:|---:|---:|
| 207 and 4,096 | 0.379 s | 4.327 s | 0.563 s | 0.206 s | 22.52 ms |
| 207 and 8,192 | 0.363 s | 8.202 s | 0.565 s | 0.208 s | 23.63 ms |
| 387 and 4,096 | 1.156 s | 15.567 s | 2.261 s | 0.522 s | 38.87 ms |

For 207 unknowns and 8,192 directions, switch to trapezoidal convolution quadrature at 96 kHz and append 284 silent steps. Of 197.966766 pJ input, slip consumed 196.168883 pJ, static storage held 0.002381 pJ and 1.795502 pJ remained. From zero, update each mode by $X'=((1+i c q\Delta t/2)X+\Delta t\,j)/(1-i c q\Delta t/2)$. Its summed energy $\sum_q X^*G_q X/(2\rho)$ matched the remainder to $2.04\times10^{-9}$ relative error. These modes can return energy. An independent far-field integral with new directions and $q=2\tan(\theta/2)/(c\Delta t)$ at midpoint angles on $(0,\pi)$ gave 1.806859, 1.806183 and 1.806233 pJ at 256 by 512, 1,024 by 2,048 and 2,048 by 4,096 directions by angles. The last exceeds the remainder by 0.598%.

#### 7. Geometry at emission and reception

**Core Idea.** Cache interactions between fixed screens by lag. Recompute every pair involving the moving disc, including its own earlier poses.

Fit trial 4's rigid transforms from the opening gauges to each of 100 samples. Use 86 level 0 unknowns, triangle centroids without subdivision and the original near correction. For all 5,050 causal pairs, evaluate the stationary BDF2 kernel with source geometry at emission and test geometry at reception. For $a= r/(c\Delta t)$ generate the exponential coefficients from $b_{-1}=0$, $b_0=e^{-1.5a}$ and $l b_l=a(2b_{l-1}-b_{l-2})$. Subtract past jump contributions before solving each current block. Use the emission pose for fixed probes with a 200-point contour of radius 0.93.

| Five CPU workers | Boundary assembly | Probe transfer | Merges | Median march over three runs | Sum |
|---|---:|---:|---:|---:|---:|
| All screens moving | 10.697 s | 4.201 s | 0.007 s | 29.94 ms | 14.935 s |
| Only disc moving, including cache construction | 2.899 s | 0.535 s | 0.299 s | 32.57 ms | 3.765 s |

These component sums exclude mesh and pose preparation. Expanded boundary and probe histories occupied 298.8 and 125.1 MB. Work and slip were 140.112792 and 82.290917 pJ for full assembly, 140.112773 and 82.290911 pJ with reuse. Minimum cumulative work less slip was 1.411 pJ in both.

| Relative history differences | Pressure | Velocity | Gauge impulses |
|---|---:|---:|---:|
| Disc only versus all moving | $1.15\times10^{-8}$ | $3.04\times10^{-8}$ | $1.44\times10^{-7}$ |
| Opening geometry versus all moving | 0.00757% | 0.02668% | 0.10969% |
| Frozen disc self interaction versus disc only | 0.00100% | 0.00088% | 0.00055% |
| Fixed level 0 versus fixed level 1 | 203.73% | 151.19% | 35.32% |

Four disc self blocks at reception and emission indices (88,87), (99,93), (62,49) and (99,70) agreed with independent 400-point contour extraction within $8.19\times10^{-12}$ relative error. Mesh sensitivity dwarfs the motion effect. This tests geometry reuse in a stationary operator. Moving-boundary transport, energy exchange and accuracy over larger excursions remain unverified.

#### 8. Whole-step propagation delays

**Core Idea.** Advance the boundary kernel by the guaranteed whole steps of flight and restore them as an exact discrete delay. This suppresses early arrivals but leaves the original passivity defect.

For each pair of fixed screens, divide the Euclidean gap between their axis-aligned bounding boxes by $h=c\Delta t$ and round down to $d$. Multiply the corresponding BDF2 block by $(z e^{s\Delta t})^d$. All near corrections had zero shift. Leave probe transfers unchanged.

In trial 5's isolated test, use $d=28$. The first 28 samples contributed 0.1494% of the full response norm before shifting and $3.85\times10^{-8}$ of it afterwards. Reducing the contour radius from $(10^{-7})^{1/240}$ to $(10^{-12})^{1/240}$ reduced the shifted ratio to $3.85\times10^{-13}$. Including sample 28 raised it to 0.0404%. The shift protects only whole steps.

Extend the mesh recipe through level 3. Each row uses 100 steps at 96 kHz, four CPU workers for setup except two at 627 unknowns, and median solve time over seven runs including endpoint probes. The final columns compare against the next finer mesh using trial 1's separate 24 by 24 receiver averages and summed face and gauge impulses.

| Unknowns | Setup (s) | Solve (ms) | Work / slip (pJ) | Pressure / velocity change | Face / gauge change |
|---:|---:|---:|---:|---:|---:|
| 86 | 1.83 | 3.20 | 140.765 / 81.552 | 16.19% / 19.81% | 12.43% / 30.09% |
| 207 | 8.62 | 13.34 | 198.031 / 112.811 | 8.94% / 12.16% | 4.75% / 11.97% |
| 387 | 27.58 | 34.00 | 220.850 / 125.307 | 8.49% / 8.76% | 2.28% / 6.24% |
| 627 | 120.15 | 84.72 | 232.014 / 131.414 | — | — |

At 627 unknowns the receiver averages cost another 8.26 s to prepare and 16.76 ms to apply. Reducing the receiver rule to 16 by 16 changed both fields by less than 0.45%. The first jump agreed with a direct zero-lag solve within $7.02\times10^{-9}$ across all meshes. The finest disc child area had a median square root of 1.58 mm against a minimum disc–source centroid gap of 0.0554 mm. Spatial convergence remains open.

At 207 unknowns doubling the rate changed endpoint pressure and velocity by 72.55% and 66.82%, interval averages by 8.71% and 10.91% and gauge impulses by 1.29%. At 96 kHz shifting changed aggregate gauge impulses by only 0.215% against unshifted BDF2, yet the target face changed by 15.89%.

Minimum cumulative work less slip stayed positive on all four driven records. For arbitrary inputs, test the Hermitian part of $A^{-1/2}(W/k)A^{-1/2}$ without slip on the unit circle. At 207 unknowns the negative eigenvalue counts at 4, 8, 12 and 16 kHz remained 2, 14, 1 and 0 after shifting. The respective minima were −0.003094, −0.030734, −0.000735 and +0.002123.

#### 9. Exact interval integration of the shell load

**Core Idea.** Hold each jump constant and average the reaction over the receiving interval. Integrating trial 2's passive kernel with the same temporal basis on both sides preserves its work pairing and resolves fractional flight times.

Expand the slip-free shell operator $Y=W/k$ into terms $C e^{-kr}/k^m$ for $m=0,\ldots,3$. At lag $\ell$ replace each by $C h^m\Delta^2[(\ell-r/h)_+^{m+1}]/(m+1)!$, where $\Delta^2$ is the centred second difference in lag and the positive part vanishes before arrival. Beyond the last shell arrival retain the constant tail $hS$. Starting from rest, solve

$$
(Y_0+A/8)j_i=\rho c ABv_i-\sum_{\ell=1}^i Y_\ell j_{i-\ell}.
$$

For trial 5's 56 isolated unknowns the closest contributing centroids were 30.410 steps apart. Two 2 mm radii brought first possible contact to 29.290 steps. The cross block vanished at lags 0–28 and its summed magnitude peaked at 58. Repeating each input twice at 192 kHz and averaging consecutive outputs reproduced the 96 kHz operator within $2.23\times10^{-16}$ relative error.

| Unknowns, 2 mm radius | Static + lag setup (s) | Median of five marches (ms) | Work (pJ) | Slip (pJ) | Static storage (pJ) | Remainder (pJ) |
|---:|---:|---:|---:|---:|---:|---:|
| 86 | 0.16 + 0.91 | 10.84 | 140.747 | 81.762 | 58.333 | 0.651 |
| 207 | 0.77 + 5.84 | 106.47 | 197.992 | 113.200 | 83.786 | 1.00488 |
| 387 | 2.42 + 20.38 | 466.32 | 220.779 | 125.805 | 93.784 | 1.18949 |

These marches omit probe fields. After 100 steps charge $q^TSq/(2\rho)$ for $q=\Delta t\sum_i j_i$. For an independent energy check along each Fibonacci direction $d$, shift each area-weighted centroid pulse by $(-x\cdot d\mp a)/c$ with weight $\pm(n\cdot d)/(8\pi a)$. Split fractional delays linearly between adjacent time bins. Integrate the squared sum over all arrivals and multiply the directional mean by $4\pi/(\rho c)$. At 207 unknowns this gave 0.999659 and 1.001525 pJ at 1,024 directions with 32 subdivisions per step and 2,048 with 64. The latter falls 0.334% below the remainder.

Separately subtract static storage from the lag sequence, half of $hS$ at zero and all of $hS$ thereafter. Apply trial 8's slip-free area normalization to a 512-point Fourier transform of the remaining finite sequence. At 207 and 387 unknowns the smallest nonzero-frequency eigenvalues were $7.03\times10^{-9}$ and $3.65\times10^{-9}$. The DC minima were $-7.19\times10^{-12}$ and $-5.09\times10^{-12}$ against theoretical zero. This sampled check complements trial 2's positivity argument.

Successive mesh refinements changed face and gauge impulses by 12.46% and 30.11%, then 4.81% and 11.98%. At 207 unknowns solving again at twice the rate changed them by 1.61% and 1.83%. Halving the radius changed them by 1.44% and 1.66%. Exact temporal integration still leaves the spatial load unresolved.

#### 11. Integrating linear jumps on nearby triangles

**Core Idea.** Preserve the variation of the jump across each nearby source triangle. This reduces the negative spectrum of trial 8's load but leaves a passivity failure at 4 kHz.

When any child pair meets the original near criterion in either direction, replace all 16 interactions of the parent pair. Project each test point onto the source plane at $P$. For source point $y$, set $u=y-P$, $z$ to the absolute distance from the test point to the plane, $r=\sqrt{z^2+|u|^2}$ and $D=(e^{-kz}-e^{-kr})/k$. For a linear basis $\phi$ and outward in-plane edge normal $\nu$, use

$$
\int_T\phi(y)\frac{e^{-kr}}{4\pi r}\,dA
=\frac1{4\pi}\int_{\partial T} D\left[
\phi(P)\frac{u\cdot\nu}{|u|^2}+\nabla_T\phi\cdot\nu\right]\,dl.
$$

Use $\phi=1$ for the curl term. Apply trial 1's square-to-triangle rule with $p$ Gauss points per axis on the test triangle and $q$ per source edge. Average the block with the transpose of the reversed pair. All replaced pairs have zero whole-step delay.

At $(p,q)=(5,16)$ the static $1/r$ integral on a unit equilateral triangle differed by −0.02755% from $4|T|^2\log 3$ and by +0.00201% from independent integration for a parallel copy 0.008048 side lengths away. For two separated disc triangles, $(9,18)$ agreed with direct order-30 product integration within $3.63\times10^{-12}$ in relative block norm at $k=1,40+100i,300+150i$ per metre.

Repeat trial 8 with four CPU workers, $(5,16)$ and seven marches. Setup and median march include endpoint probes. The last column uses separate receiver averages and compares with the next finer mesh.

| Unknowns | Ordered near pairs | Setup (s) | March (ms) | Work / slip (pJ) | Pressure / velocity change |
|---:|---:|---:|---:|---:|---:|
| 86 | 2,421 | 6.43 | 3.20 | 142.762 / 82.773 | 15.39% / 18.66% |
| 207 | 5,231 | 24.78 | 28.43 | 200.323 / 114.152 | 8.44% / 10.89% |
| 387 | 9,036 | 68.38 | 49.02 | 223.077 / 126.599 | — |

At 207 unknowns the correction changed pressure and velocity by 3.73% and 4.75% relative to the corrected fields. Increasing the orders to $(8,24)$ changed them by 0.021% and 0.045%. Trial 8's slip-free negative counts at 4, 8, 12 and 16 kHz fell to 1, 0, 0 and 0. The 4 kHz minimum moved from −0.000344 to −0.000339 at higher order. Including all zero-delay pairs with overlapping centroid-centred bounding spheres at $(5,16)$ raised the count at 4 kHz to seven. Extending the correction alone cannot establish passivity.

#### 12. Integrating continuous triangles over flight-time intervals

**Core Idea.** Pair trial 9's constant time intervals directly on the linear screen elements. Integrate the part of each source triangle that arrives during each interval, eliminating the shell radius.

Measure lengths in units of $h=c\Delta t$. For each test point $x$, clip each source triangle to successive balls of integer radius about $x$. Difference the clipped integrals to obtain moments of $1/r$, $1$, $r$ and $(y-P)/r$ over each band $l\le r<l+1$, where $r=|y-x|$ and $P$ is the projection of $x$ onto the source plane. Evaluate the moments analytically along the straight edges and circular arcs. The vector moment and the constant-basis $1/r$ integral give the linear-basis integral as in trial 11.

For each band, weight the paired curls divided by $4\pi r$ by $(l+1-r)^2/2$ at lag $l$, $1-(l-r)^2/2$ at $l+1$ and one thereafter. Weight the paired normal basis functions divided by $4\pi r$ by +1 and −1 at the first two lags only. Use trial 1's order-$p$ triangle rule for $x$, restore the area factor $h^2$ and symmetrize each lag. Use trial 9's solve and storage calculation with $hS$ equal to the constant tail.

With 56 isolated unknowns and $p=8$, the cross block first contributed at lag 28 and its summed magnitude peaked at 58. Repeating the inputs and averaging successive outputs at 192 kHz reproduced the 96 kHz operator to $2.51\times10^{-15}$ relative error. Raising $p$ from 8 to 12 changed the cross block by 3.81% but its sum over both spatial indices by only 0.137%. From 32 to 48 these changes fell to 0.0158% and 0.000406%. The tiny amplitude at lag 28 remains unresolved.

The full replay used three CPU assembly workers and 100 steps at 96 kHz. March times are medians of five runs without probes. The measured march retained the record. For fixed geometry the constant tail permits a running sum of older jumps once the last varying lag passes.

| Unknowns | $p$ | Assembly (s) | March (ms) | Work / slip (pJ) | Storage (pJ) | Remainder (pJ) |
|---:|---:|---:|---:|---:|---:|---:|
| 86 | 8 | 1.89 | 15.24 | 142.134 / 82.409 | 58.862 | 0.86328 |
| 207 | 8 | 7.59 | 224.80 | 199.905 / 113.925 | 84.587 | 1.39296 |
| 387 | 8 | 23.33 | 931.77 | 222.778 / 126.447 | 94.641 | 1.69003 |
| 627 | 6 | 27.79 | 1,317.57 | 233.680 / 132.407 | 99.396 | 1.87803 |

Applying trial 9's spectral test to the continuous triangles gave no negative nonzero-frequency eigenvalues. Across these meshes the minimum was $2.08\times10^{-7}$ and DC magnitudes stayed below $8.0\times10^{-14}$. At 45 logarithmically spaced angles from $10^{-8}$ to 0.012 radians per step, subtracting the DC matrix using $\cos(l\theta)-1=-2\sin^2(l\theta/2)$ and dividing by $\theta^2$ gave a minimum eigenvalue above 0.00138. Frequencies between samples remain unchecked. At 207 unknowns increasing $p$ from 8 to 12 changed face and gauge impulses by 0.034% and 0.055%. Doubling the rate changed them by 0.285% and 0.250%. Refining from 387 to 627 at fixed $p=6$ still changed them by 2.28% and 6.23%.

For an independent check of eventual radiation, difference consecutive jumps including the terminal return to zero. For each direction $d$, project each triangle onto the delay axis $-x\cdot d/c$ in physical units. Weight its piecewise quadratic density of jump differences by $(n\cdot d)/(4\pi c)$. Sum before squaring and integrate over all arrivals with trial 9's angular normalization. At 207 unknowns, 4,096 uniform Fibonacci directions with 128 bins per step gave 1.13958 pJ, 18.19% below the remainder.

Concentrate directions near the four distinct normals by allocating equal counts to each, with uniform polar midpoints on $(0,\pi)$, Fibonacci azimuths offset uniformly by 0 to 0.02 radians and random bin phase (NumPy seed 449). Divide each directional energy by $\operatorname{mean}_n[2/(\pi|n\times d|)]$. With 64 bins per step, 8,192 and 32,768 directions gave 1.413070 and 1.394485 pJ in 15.62 and 62.47 s. The latter exceeds the remainder by 0.109%. This integral includes waves still in flight at step 100.

##### Streaming the fixed-screen load

**Core Idea.** For a fixed mesh of diameter $L$, the load equals $hS$ at every lag from $D=\lceil L/h\rceil+1$ onward. Keep the last $D-1$ jump vectors in a ring. Multiply the sum of all older jumps by $hS$ once per step. After solving, add the evicted vector to that sum and insert the new jump.

At 207 unknowns, $p=8$ and 96 kHz, $L/h=154.808498$ and the last lag change occurred at 156. The 155 vectors and older sum occupied 258,336 bytes out of 54,291,960 bytes in persistent solver arrays. Against full convolution, 100 driven steps then 412 silent steps gave relative jump and impulse differences of $2.96\times10^{-14}$ and $1.54\times10^{-14}$. Five repetitions of the drive gave $7.43\times10^{-14}$ and $3.68\times10^{-14}$. All energy entries agreed within $4.4\times10^{-13}$ pJ.

Assembly took 5.81 s in this run. After 100 warm-up steps, eight blocks of 1,000 steps repeating the drive took 2.11–2.46 ms per step. Resident process memory was 125,788,160 bytes at every block end. Work per step and storage are independent of elapsed time for this fixed geometry. The static sum requires a common operator for all older poses.

#### 13. Shortening contact history after separation or sliding

**Rejected for continuous use.** Both storage and query time can grow linearly with elapsed history. Even uninterrupted sliding along one axis can leave the other axis dependent on the entire record.

**Core Idea.** Forget earlier motion when every point on the chart is open or both tangential components reach known friction limits everywhere. Reconstruct only the endpoint stress for each missing coordinate.

Repeat trial 6 on the same fixed disc chart with unchanged modal displacement. Bound preload using the mean strain plus or minus the disc radius times each strain gradient norm. Propagate pressure and trial shear bounds from translations. Pad displacements by $2\times10^{-7}$ m. For the 8.101 mm radius, rotation entry changes of at most $2\times10^{-7}$ contribute at most $2.30\times10^{-9}$ m per component and the modal contribution is at most $6\times10^{-11}$ m. This engineering margin applies only to the tested chart.

Clear history when the upper pressure bound is negative. For positive lower pressure, clip shear bounds to the friction limits. If each trial shear interval lies entirely beyond one signed limit even at maximum pressure, retain only the signs and the motion needed to recover that endpoint pressure. Otherwise retain the motion. At query time start from preload, zero or the signed limits and apply the remaining affine increments in order, counting only motion after touch. Fall back to trial 10 if the bounds or trajectory checks fail.

The original, batched replay and shortened history took 99.360, 22.988 and 13.692 s respectively. History queries fell from 10.377 to 0.462 s plus 1.83 ms to maintain bounds. The 18,880 missing instances required 22,848 retained motion evaluations versus 102,784 prior evaluations including preload. No query fell back. All 34,592 ordered memories matched the original exactly. The two batched runs also matched on every recorded load and event. The largest absolute panel residual remained 0.556 nJ.

For 128 coordinates alternate the settled pose with tangential offsets in trial 6's units for 8, 32 and 128 steps. At (4, 3) only one motion survived at each length. At (0.1, 0.05) and (4, 0.05) all motions survived. Median queries over five runs at 128 steps took 0.64, 40.22 and 38.09 ms respectively and agreed exactly with replay. Without opening or simultaneous saturation on both axes, history depth still grows linearly.

#### 14. Advancing a fixed set of material points

**Core Idea.** Precompute the material coordinates that refinement may request and advance all their stresses once per panel. New queries read current state directly. This bounds contact memory at the cost of updating points that refinement may never visit.

Bisect both disc chart coordinates at each level and place two Gauss nodes per axis in each tile. Include every tile through level 6. At levels 7–10 include every angle for the first eight radial tiles. The initial two-tile choice missed a request on the second panel of trial 6. Widen the band before restarting the run. This uses no future motion trace. Reject unsupported coordinates, changed pairs, bounds or modal displacement. Starting from settled preload, clear open endpoints and apply trial 13's post-touch friction update to closed endpoints.

For $S$ sites and $m=150$ modal coordinates, the cached projections require $O(Sm)$ storage and update work per panel. Indexed retrieval of $Q$ stresses takes expected $O(Q)$ work. At 83,284 sites, persistent arrays used 608,306,336 bytes including 1,998,816 for current stresses and the rest for geometry and preload. The index added about 792,176 bytes. These figures exclude scratch space.

Setup took 8.373 s. The eight panels took 12.040 s including 5.744 s for full updates and 13.358 ms for 18,880 lookups. There were 2,676 current retries, zero historical retries and no fallback. All 34,592 ordered memories and event flags matched the original. Maximum absolute differences in force and work were $1.735\times10^{-18}$ N and $1.735\times10^{-18}$ J. The peak absolute panel residual remained 0.556 nJ.

Separately, the narrower 37,204-site set covered trial 13's sticking and mixed tests at 8, 32 and 128 steps. Queries for 128 sites matched replay exactly and took about 60 microseconds versus 4–54 ms for replay. Advancing the set cost about 320 ms per step, roughly 41 s over 128 steps. The lookup savings alone do not establish an overall speedup. Coverage beyond the tested refinement patterns remains unverified.

#### 15. Retaining the emitting pose in a moving disc load

**Core Idea.** Give each selected disc pose its own copy of the seven disc basis functions. Share the other 79 functions. This lets trial 12's older sum retain the emitting geometry even after the disc moves.

Fit a rigid transform from the initial disc gauges to each recorded pose by least squares. Assemble trial 12 at $p=8$ over the union of poses, including interactions between different copies of the disc. Let $P_i$ distribute the physical jump at step $i$ linearly between adjacent pose samples by record index. For lag $l$ use $P_i^T H_l P_{i-l}$, keeping the slip and gauge maps in the original 86 coordinates. Store $P_i j_i$ in the ring and use its cumulative sum for static energy. The union diameter was $154.68564h$, giving 155 recent vectors and one older sum.

The reference assembled all 100 poses in 117.88 s and summed every emission directly. To exercise the tail, repeat the sequence 0 through 99 then 99 through 0 twice, taking the recorded speed at each index without changing its sign. This synthetic test spans 400 steps. Errors are relative norms against direct summation. The last column compares jumps from step index 156 onward.

| Pose indices | Peak position error (nm) | Jump | Gauge impulse | Later jump |
|---|---:|---:|---:|---:|
| 0 | 1,681 | 0.1876% | 0.2131% | 0.5636% |
| 0, 99 | 49.05 | 0.0899% | 0.0875% | 0.3039% |
| 0, 25, 50, 75, 99 | 8.53 | 0.0191% | 0.0163% | 0.0752% |
| Every tenth index plus 99 | 1.55 | 0.00358% | 0.00317% | 0.0141% |

With five poses the original 100 steps gave 0.00641% jump and 0.00548% impulse errors. Over 400 steps work, slip, static storage and remainder were 172.0860, 88.2238, 82.9936 and 0.86858 pJ versus 172.0707, 88.2130, 82.9889 and 0.86885 pJ directly. Snapping both runs to the same five poses reduced relative jump error to $2.81\times10^{-14}$ or less. Freezing all disc-to-disc blocks at the first pose changed the five-pose impulse by 0.195%.

Five poses took 2.922 s to prepare with three CPU workers. History used 142,272 of 16,554,728 solver array bytes. After 200 warm-up steps, eight blocks of 1,000 steps took 0.662–0.907 ms per step without probes. Resident memory was 88,268,800 bytes at every block end. Trial 9's spectral test on the expanded basis gave a minimum of $1.33\times10^{-10}$ at 256 nonzero frequencies. These checks cover a small prescribed displacement with a fixed pose set. They omit swept boundary work and cannot establish passivity for general motion.

#### 16. Resolving the disc rim and projecting the load

**Core Idea.** Concentrate triangles near the rim on both facing screens. Integrate the gauge fit against the linear basis and use the consistent mass matrix for slip.

Repeat trial 12 at 96 kHz. Replace $AB$ by $G=\int\phi B(x)\,dA$ using order 6 and return impulses through $G^T$. Replace $A$ in the slip term and loss by $M=\int\phi\phi^T\,dA$. For each probe integrate $(x-y)\cdot n/(4\pi|x-y|^3)$ against the linear basis over each flight band $l$ using clipped solid angles and edge moments. Apply weights $l+1$ and $-l$ at lags $l$ and $l+1$. Compare face and gauge impulses and nine probe pressures over the first 100 steps in that order, relative to the finer result.

On the original 387 to 627 refinement at $p=6$, changes were 2.28%, 6.23% and 9.05%. Using only $M$ gave 0.89%, 4.76% and 8.62%, only $G$ gave 2.28%, 5.87% and 9.01%, and both gave 0.89%, 3.65% and 8.57%. Pressure remained sensitive to the mesh.

For $n$ rings use $6i$ points at radius $R[1-(1-i/n)^2]$ for $i=1,\ldots,n$ around the disc centre, with $R=22$ mm. Project the centre and rings onto the source. Add a source ring of $6n$ points just outside the rim at the offset below, then four equally spaced radii from 38 mm to the source edge with 18, 24, 30 and 36 points. Keep the other screens at level 1. Setup includes projection and three-worker assembly at $p=6$. Times exclude meshing and probes.

| Rings | Offset (% of $R$) | Unknowns | Setup (s) | March (s) | Work / slip / storage / remainder (pJ) | Change to next mesh |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 2.0 | 489 | 11.334 | 0.843 | 245.893 / 138.754 / 104.670 / 2.469 | 0.196% / 1.122% / 1.145% |
| 8 | 1.6 | 585 | 13.805 | 0.963 | 249.350 / 140.697 / 106.157 / 2.496 | 0.0446% / 0.556% / 0.477% |
| 9 | 1.2 | 693 | 18.153 | 1.375 | 251.223 / 141.751 / 106.965 / 2.507 | — |

At eight rings raising $p$ to 8 changed the three outputs by 0.0197%, 0.0291% and 0.118%. The original 627-unknown result differed from the graded 693-unknown result by 4.316%, 12.365% and 20.766%. As a separate check, isolate the disc at $p=8$ with at least 36 rim points. Compare $\rho h a^T H_{\infty}^{-1}a$ for lumped areas $a$ against added mass $8\rho R^3/3$. With 5, 7 and 9 rings, uniform radii underestimated it by 7.45%, 5.34% and 4.09%, graded radii by 3.33%, 1.84% and 1.31%. The small changes between successive graded meshes do not bound absolute error.

#### 17. Reconstructing contact stress independently on each axis

**Core Idea.** Keep a separate starting stress and pose for each tangential axis. One axis can slide while the other retains its elastic displacement without recording every panel.

Use trial 13's chart and bounds. Start each component from preload, a signed friction limit reached everywhere, or the shear accumulated since local touch. Find the touch fraction by dividing the negative opening normal displacement by its increment. Add the net elastic shear change from the stored pose and clip at the local pressure limit. Clear both components on full separation. After partial sliding, retain this representation only if the lower bound on outward shear increment exceeds the upper bound on limit growth or the component saturates everywhere. Otherwise an earlier slip boundary can affect the result. Reject unresolved reversals, partial opening, changes of pair, chart or modal displacement, and motion outside the tested bounds.

With fixed modal displacement the history update uses constant space and work in elapsed panels. Queries at $Q$ arbitrary coordinates cost $O(Qm)$ for $m$ modes. Estimated owned state was 2,696–3,768 bytes excluding shared chart data, caches and scratch space. On trial 6's eight panels the following times include refinement and solving in the totals. Updates and queries are parts of those totals.

| Method | Field setup | Updates | 18,880 queries | Including field setup | Including fixture setup |
|---|---:|---:|---:|---:|---:|
| Independent axes | 0.165 ms | 1.067 ms | 313.514 ms | 6.630 s | 25.480 s |
| Trial 14 rerun | 10.443 s | 6.199 s | 13.828 ms | 24.360 s | 43.142 s |

All 34,592 ordered memories and event flags matched the original with 2,676 current retries and zero historical retries. Maximum force and work differences were $1.735\times10^{-18}$ N and $1.735\times10^{-18}$ J. Peak absolute panel residual remained 0.556 nJ. On trial 13's (4, 0.05) path, 128 updates took 4.255 ms versus 96.21 s for trial 14. Stresses at 128 sites agreed within $1.43\times10^{-14}$ Pa after 8, 32 and 128 steps.

At 1,024 coordinates sampled uniformly in chart coordinates with NumPy seed 2814, all eight panels matched pointwise replay exactly. Moving along the first axis through offsets 0, 0.85, 0.88, 0.91, 0.94, 0.97, 0.99 and 1.02 in trial 6's units grew the saturated set from 21 sites after the first move to all 1,024. Maximum stress error was $9.10\times10^{-13}$ Pa. Reversing from 0.91 to 0.85 triggered rejection. A general reversal still needs additional state.

#### 18. Accounting for swept energy at a moving screen

**Core Idea.** Track reflected wavefronts between two screens and integrate the energy swept by the moving screen on each side separately.

Use 25 independent one-dimensional columns with the recorded disc gauge areas held fixed (total 0.00152053084433746 m²). Point $x$ downwards from a stationary screen at $z=5$ mm. Place the moving screen at $g=0.005-z_{\rm disc}$ in metres. This inverted synthetic geometry isolates boundary motion. It represents neither the physical A04 air film nor a three-dimensional moving BEM. Difference the 100 poses at 96 kHz to give 99 constant speeds $u$ per column. Gaps ranged from 55.915 to 135.639 µm and peak speed was 1.910 mm/s.

Start at rest with outgoing waves outside. For slip impedance $8\rho c$, reflect each front with factor $R=0.8$ and launch a leftward change $-R\Delta u$ at each speed change. Advance at $\pm c$ to each intersection with $0$ or $g+ut$. Reject closed gaps and sonic or faster motion. Integrate between arrivals. For pressure $p$ and air speed $v$, use energy density $e=(p^2/(\rho c^2)+\rho v^2)/2$. Charge the work balance $+ue$ outside and $-ue$ inside per unit area and time, counting outward flux relative to each screen.

| Work (pJ) | Slip (pJ) | Swept outside (pJ) | Swept inside (pJ) | Export (pJ) | Final cavity energy (pJ) |
|---:|---:|---:|---:|---:|---:|
| 1691.374655636 | 1539.744588303 | 0.000163786 | −0.006647253 | 150.687539967 | 0.949010832 |

The unrounded imbalance was below $10^{-12}$ pJ. Freezing the gap while retaining the drive reduced final storage by 0.687%. For a separate 100 µm initial gap and constant Mach number $M=\pm0.01$, compare 37 equal steps through $37.2g_0/c$ with a geometric reflection series. Returns to the moving screen occur at $t_k=g_0[((1+M)/(1-M))^k-1]/(Mc)$. Relative errors in integrated pressure jump, storage and export were below $7\times10^{-16}$. Net swept energy was −1.587% of work during expansion and +1.610% during compression.

Reuse a front slot only when its remaining speed change is at most $10^{-28}$ m/s. Four slots per column failed this check. Increasing from 12 to 18 changed each energy by less than $3\times10^{-14}$ pJ. With 12 slots, nine consecutive blocks of forward speeds followed by negated speeds in reverse order took 2.523–2.676 ms per step. State arrays occupied 5,500 bytes and resident memory was 35,344,384 bytes at every block end. Wider gaps or weaker attenuation can exhaust the same budget.

#### 19. Retaining slip boundaries through reversals

**Core Idea.** Group points by friction limit. A reversal can leave a different last slip position in each interval of limits. Store those intervals and find the applicable one by binary search.

Hold trial 17's normal pressure, chart and modal displacement fixed. Let $x$ be the negative first-axis offset in units of 1.734295729 mm. Divide shear stress $\tau$ and friction limit $p$ by 4045.198958 Pa. The chart bounds give $p\in[a,b]=[0.844287486,1.001477113]$. For $r=\tau-x$, clip both initially linear bounds $-p,+p$ to $[-p-x,p-x]$ at each move. Clip preload between the resulting envelopes and add $x$ to recover stress. At trial 17's 1,024 sites, offsets 0.85, 0.88, 0.91 and 0.85 gave 21, 203, 424 and 0 strict slides. All flags matched pointwise replay and peak stress error was $3.202\times10^{-10}$ Pa.

For a nested path saturate at $x=-1.1$, leaving one curve $r=-p-x$. Add $2(-1)^{i-1}[b-(b-a)i/(N+1)]$ for $i=1,\ldots,N$. Independent updates $\tau\gets\operatorname{clip}(\tau+\Delta x,-p,p)$ at the quarter and three-quarter points of each equal strip confirmed alternating slopes of exactly $\pm1$. Each reversal adds a genuine piece. Alternating $x=-0.91,+0.91$ instead retained three pieces across both envelopes through 4,096 moves.

Compare a growing list for the single saturated curve with two preallocated envelopes of $B=N+1$ pieces each. The latter store an endpoint, slope and anchor per piece in $48B$ array bytes overall. Binary search finds the suffix replaced by clipping. Prepare both edits before committing either. Update and single-point query each cost $O(\log B)$ even when resetting to $x=-2$. Times below are medians of 11 runs, averaging the last 64 updates and 4,096 uniform limit queries (NumPy seed 2814).

| $N$ | Distinct pieces | Growing list (bytes) | List reset (µs) | Preallocated update / query / reset (µs) |
|---:|---:|---:|---:|---:|
| 64 | 65 | 7,004 | 23.3 | 3.184 / 0.940 / 7.7 |
| 256 | 257 | 25,348 | 77.4 | 4.686 / 1.062 / 13.0 |
| 1,024 | 1,025 | 100,548 | 293.8 | 6.019 / 1.187 / 15.5 |
| 4,096 | 4,097 | 394,308 | 1,165.5 | 7.092 / 1.289 / 16.9 |

At 16,384 points sampled uniformly by disc area (seed 2814), $B=64$ matched direct clipping exactly for the short reversal, 1,024 cyclic moves and 1,024 alternating moves starting negative with uniform magnitudes in [0.844, 1.01] (seed 43). Peak combined counts were 2, 3 and 24. For $N=1024$, budgets 64 and 512 rejected panels 65 and 513 counting initial saturation. Pose and queries remained unchanged. Budget 1,025 completed with 2,049 entries across both envelopes. No fixed piece count covers arbitrary nested reversals.

Extending the cyclic and random paths to 131,072 panels each with $B=64$ gave peak counts of 3 and 30. Arrays remained at 3,072 bytes. At every 16,384-panel checkpoint, queries at 128 sites matched direct incremental clipping exactly.

As a bounded approximation, sample both envelopes on 512 equal intervals and interpolate linearly. Compare with direct clipping in the 16,384-site runs, averaging elastic work by endpoint stresses and charging slip at the limit. The exact envelopes reproduced stress, work and heat with peak balance residual below $1.1\times10^{-10}$ nJ. Interpolation gave the following errors.

| Path | Peak stress error (Pa) | Strict slide mismatches | Total work / heat error (nJ) | Peak balance residual (nJ) |
|---|---:|---:|---:|---:|
| Cyclic | 0.0942 | 17,885 | −35.092 / 17.548 | 0.0343 |
| Random | 0.6206 | 10 | −138.614 / 0.438 | 0.3857 |
| Nested | 0.6194 | 1,025 | −140.881 / 6.132 | 0.3153 |

Every cyclic mismatch had at least one trial stress within $10^{-12}$ normalized units of the limit. Both stresses exceeded that distance for every random and nested mismatch. The diagnostic distance did not change the slide test.

#### 20. Refining the source beyond the disc

**Core Idea.** Vary the outer source mesh independently of the rim. Pressure contributions from the facing screens largely cancel, so a small change in work can accompany a large change at the probes.

Use trial 16's nine rings, 1.2% offset, level 1 elsewhere and $p=6$. Place $m+1$ equally spaced source rings from 38 to 102.5 mm with $6(m+i)$ points on ring $i=0,\ldots,m$. Compare the first 100 steps at 96 kHz against the finer mesh in each pair. Times for the finer mesh separate three-worker setup, marching and probe evaluation. Meshing is excluded.

| $m$ | Finer unknowns | Face / gauge / pressure change | RMS pressure difference (mPa) | Setup / march / probes (s) |
|---|---:|---:|---:|---:|
| 3 to 5 | 831 | 0.691% / 1.836% / 5.355% | 0.15933 | 26.663 / 2.123 / 0.092 |
| 5 to 7 | 1,041 | 0.216% / 0.538% / 2.200% | 0.06547 | 39.263 / 3.224 / 0.114 |
| 7 to 9 | 1,323 | 0.103% / 0.222% / 1.278% | 0.03803 | 58.575 / 4.714 / 0.133 |

Work changed by less than 0.00164% in each pair. Reference pressure was about 2.976 mPa RMS. The first two probes accounted for 72.68%, 81.98% and 86.16% of squared pressure differences. At $m=3$, the pressure norms from the disc and source nodes within 23 mm of the projected disc centre were 0.38165 and 0.30048 Pa separately, 0.09034 Pa together and 0.08930 Pa including all other nodes. Recombining the contributions reproduced the full pressure within $6\times10^{-17}$ Pa.

At $m=5$, raising $p$ to 8 changed face impulse, gauge impulse and pressure by 0.00507%, 0.00970% and 0.05440%. Adding two equally spaced 54-point projected rings between the offset ring and 38 mm at $p=6$ changed pressure by 4.453%. At $m=3$, raising the other screens to level 2 changed pressure by 0.213%. Increasing the rim count from 9 to 10 to 11 rings with offsets of 1.2%, 1.0% and 0.8% changed pressure by 0.453% then 0.320%. Trial 16's isolated added mass check at 11 and 13 rings underestimated the exact value by 1.074% and 0.792%. These separate checks leave global pressure convergence unresolved.

#### 21. Relaxation between reversals

**Core Idea.** A scalar slider needs only its current elastic shear at each material point. Recovering shear at arbitrary points across a continuous chart is a separate problem. Relaxation reduces the influence of old reversals but can leave every boundary distinct.

Use trial 19's units, preload and paths with $N=1024$, 16,384 area samples and one constant-speed panel per 96 kHz step. These are synthetic stress tests. For a Maxwell element with relaxation time $M=1,16,1024,10^6$ panels, set $q=e^{-1/M}$ and $\beta=M(1-q)$. Slide strictly when $|q\tau+\beta\Delta x|>p$. Clip this trial shear to $[-p,p]$. Integrate input work until and after reaching the limit, charging viscous heat at rate $\tau^2/M$ and sliding heat at $p|\Delta x-\tau/M|$ while sliding, in panel time. Multiply mean normalized force and energy by 0.833796 N and 1.446049 mJ respectively.

Store each envelope piece with its creation time so its slope decays as $\pm q^{\rm age}$. Against direct Maxwell updates, all slide flags matched, peak shear error was below $7\times10^{-11}$ Pa and peak panel imbalance below $3\times10^{-10}$ nJ. Independent ten-point Gauss integration before yield at 1,024 sites agreed on work and each heat within $6\times10^{-9}$ nJ per panel for increments $-2,0,0,2$ then 256 uniform draws on $[-2,2]$ (seed 2814).

Changing the law changed the results. On the cyclic path at $M=1024$, 62 flags differed from trial 19's law. Input work rose from 28.74653 to 29.13268 mJ with 0.39857 mJ viscous and 28.14985 mJ sliding heat. Holding $x=-0.91$ for 1,024 more panels relaxed force from -0.75035 to -0.27604 N and released 0.50651 mJ without sliding. Trial 19's force stayed at -0.75057 N.

Starting with zero shear, visit $x=0.9,-1.1$ to saturate $[a,0.91]$. Apply $\Delta x_i=(-1)^{i-1}(1+q)w_i/\beta$ with $w_i=0.91-(0.91-a)i/(N+1)$ for $i=1,\ldots,N$. Motion stayed within $[-1.1,0.9]$ but reached 333 m/s. Of 1,025 alternating slopes, double precision recovered the expected sign at paired quarter-strip samples in 28, 416, 1,025 and 1,025 strips respectively. All four runs rejected panel 65 with $B=64$ pieces per envelope. The same budget covered 131,072 cyclic or random panels with at most 52 pieces combined.

Arrays used $64B$ bytes. With $B=N+2$ and $M=1024$, median update / query / reset times were 11.35 / 1.75 / 16.50 µs at $N=1024$ and 13.49 / 1.91 / 19.40 µs at $N=4096$ (11 runs, last 64 updates, 4,096 queries, reset increment -4). Times exclude force and energy integration.

#### 22. Bounding the effect of discarded history

**Core Idea.** Propagate both extremes of unknown shear. Clipping cannot increase their separation, so each Maxwell step contracts uncertainty by at least a factor of $q$.

Start with known preload. Every $K$ panels start another envelope pair from $[-p,p]$ and replace the older pair once the newer one has advanced $K$ panels. In real arithmetic the midpoint error is at most $4045.198958\,b\,q^K$ Pa after replacement. For an illustrative 0.1 Pa target the four arrays of pieces use $96(2K+1)$ bytes. Time the last 128 updates and 4,096 single-site interval queries over five runs (medians). Use trial 21's alternating increments with $b$ replacing 0.91 and initial increment $-1.1/\beta$.

| $M$ | $K$ | Array bytes | Reversals | Update / query (µs) |
|---:|---:|---:|---:|---:|
| 1 | 11 | 2,208 | 4,096 | 7.18 / 0.89 |
| 16 | 170 | 32,736 | 4,096 | 13.50 / 1.04 |
| 1,024 | 10,864 | 2,085,984 | 32,656 | 20.04 / 1.44 |
| 1,000,000 | 10,609,348 | 2,036,994,912 | — | Estimate only |

At 16,384 sites on trial 19's 1,024 random moves, $M=1,K=11$ gave peak errors of 0.01577 Pa and 1.44 µN against direct Maxwell updates. Two site-panel intervals straddled a slide threshold. Continuing with the midpoint changed one strict flag and gave a peak imbalance of 2.20979 nJ because replacing the interval can change stored energy. Rejecting ambiguous steps instead stopped at panel 430 with queries unchanged. At $M=1024,K=10864$, tests with 128 sites and $N=32768$ on cyclic, random and both nested paths had no ambiguous flags and peak error below $5.3\times10^{-6}$ Pa. Floating-point interval endpoints missed direct shear by up to $1.85\times10^{-11}$ Pa in these longer runs.

No finite $K$ guarantees strict flags for arbitrary drives. At $p=0.92$, hold $\tau=\pm0.8$ initially at rest for $K$ steps then apply $\beta\Delta x=p$. The trials $p\pm0.8q^{K+1}$ give opposite decisions. The contraction also applies only to relaxing branches. A parallel rate-independent slider weighted by 0.1 retains $\mp72.814$ Pa after excursions to $\pm1.1$ and back to zero, however long the hold.

#### 23. Replacing contacts after a fixed travel

**Core Idea.** Accumulated slip and imposed travel give different lifetimes. Travel counts elastic motion too, so replacement can erase preload even without sliding.

For trial 19's nested path from zero shear, accumulate absolute plastic slip separately at the quarter and three-quarter points of each strip, starting from the largest limits. Through strip $j$ the slip grows as a constant initial contribution plus $O(j^2/N)$ because successive excesses grow in steps proportional to $1/(N+1)$. Before either sample reached 0.5 slip, 13, 25, 51, 102 and 204 consecutive strips retained alternating slopes for $N=64,256,1024,4096,16384$. This $\sqrt N$ growth defeats a fixed piece budget based on slip alone.

Instead split the contact into $K=16$ equal groups with first replacement distances $(i+1/2)L/K$ for $i=0,\ldots,K-1$, $L=8$. Accumulate $|\Delta x|$, split the panel at replacement, dissipate stored energy, reset shear to zero and repeat every $L$. Require $|\Delta x|<L$. Each additional retained reversal needs at least $2a$ travel, giving $B=1+\lfloor L/(2a)\rfloor=5$ pieces per envelope. Envelope and distance arrays used 3,968 bytes. At $N=4096$ the last 64 nested updates averaged 34.05 µs each and 4,096 single-site group averages took 13.99 µs each (seven-run medians).

At 1,024 sites the envelopes exactly matched direct group states. On the nested path with $N=1024$, input work of 238.876 mJ went to sliding (189.151), replacement (49.219) and increased storage (0.506), with peak panel imbalance below $2\times10^{-10}$ nJ. Without replacement, work was 66.175 mJ. Counting any strict slide before or after a reset in any group added 522,683 site-panel events and missed none of the original 526,917. Separately, at 256 sites and $N=128$, peak force differences from 512 groups fell from 26.70 to 1.52 mN as group count rose from 16 to 256.

Move to $x=0.4$ then repeat $0.45,0.4$ for 100 cycles. At 1,024 sites neither law slid. Replacement dissipated 0.14072 mJ and reversed final force from +0.33197 to -0.04169 N. The 0.5 spacing synchronized all 16 groups with the same phase. Integrating uniformly over travel ages gives mean birth position 0.425 and hence final force $-0.025(0.833796)=-0.020845$ N. The sign change survives exact age integration.
