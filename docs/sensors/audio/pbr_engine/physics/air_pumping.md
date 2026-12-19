# Vented gap

This CPU reference resolves a small perturbation about a fixed gas volume. Each independent cavity is sealed or vents through one short groove to free space. The producer must identify each physical opening once, exclude it from structural aperture radiation, supply the gas properties, effective dimensions, calibrated linear flow resistance, and attest the initial pressure and flows. This excludes mutually coupled mouths, changing seals, large volume excursions, jets and turbulent flow.

```mermaid
flowchart LR
    Stroke[Volume decrease] --> Gas[Compressible storage]
    Gas -->|One volume flow| Groove[Plug inertia and viscous loss]
    Groove --> Sphere[Equivalent pulsating sphere]
    Sphere --> Near[Reactive storage]
    Sphere --> Wave[Outgoing pressure and energy]
```

For density ρ, sound speed c and reference volume V, compliance C = V/(ρc²) follows from the linear bulk modulus. A uniform groove with effective length ℓ and area A has plug inertia L = ρℓ/A by momentum balance. For imposed compression rate S, cavity pressure p, flow q, resistance D and mouth pressure b, use C dp/dt = S − q and L dq/dt = p − Dq − b. Sealing imposes zero flow.

We approximate the exterior by a sphere of specified equivalent radius a. Dividing [Massa's pulsating sphere impedance, equation 3i-2](https://www.massa.com/wp-content/uploads/2017/08/Radiation-of-Sound-by-Frank-Massa-1.pdf) by sphere area gives the parallel combination of R = ρc/(4πa²) and M = ρ/(4πa). Thus b = R(q − u) and M du/dt = b for reactive flow u. Outgoing pressure at radius r ≥ a is b a/r delayed by (r − a)/c. The sphere radius requires independent geometric or acoustic evidence.

Implicit midpoint integration of the three balances yields an exact discrete work identity up to roundoff. Multiplying by the midpoint pressure and flows gives p S Δt = Δ[(C p² + L q² + M u²)/2] + (D q² + b²/R) Δt. The final term includes the integrated outward wave flux once. Resolve both the groove resonance and exterior relaxation when choosing a step. Stability alone cannot guarantee accuracy.
