# Measured contact preload

One-sentence responsibility: define the engine-independent evidence contract for static contact loads measured before an impact, without importing Newton, physics or render.

```mermaid
flowchart LR
    RAW["Newton raw contact snapshot"] --> ADAPT["audio adapter<br/>contact manifold → support port"]
    ADAPT --> PRE["MeasuredContactPreload<br/>port loads · window · provenance"]
    PRE --> OBS["CausalSceneObservation.group_preloads"]
    OBS --> STAT["group statics"]
    STAT --> USE["measured preloads"]
    STAT --> DIAG["force and moment residual diagnostics"]
```

## Purpose

A sustained contact's tangent stiffness depends on its static normal load, not on the strike impulse that follows. `MeasuredContactPreload` carries the stable pre-impact load evidence that the audio adapter derives from Newton's solved contacts. It is optional: an observation without it retains the analytic free-body fallback.

The contract names support ports rather than Newton shapes. The adapter owns the geometric association between one or more contact-manifold points and a scene's physical foot, line or other support port; core only declares the resulting evidence.

## Contract roles

A measured preload statement identifies the support port pair each load belongs to, the force and moment impulses accumulated over the stated window, and the observation provenance needed to trace it back to the simulation capture. Group statics derives average wrenches and equilibrium residuals from this evidence.

The statement is immutable evidence. Core does not solve contact equilibrium, infer missing loads, classify a strike, or decide modal stiffness from it.

## Coverage is all-or-none

When a group supplies measured preload evidence, the evidence must cover every load-carrying support contact in that group. Unknown ports, duplicate entries, non-finite or non-positive supporting loads, and incomplete coverage are invalid. A partial measurement is never completed with analytic values, because that would mix two physical sources without saying which contact was observed.

Analytic fallback is selected only when no measured preload is supplied for the group. It closes the free body from member weights and declared boundary loads, then distributes compression-only reactions over the contact geometry.

## Residuals diagnose model mismatch

Group statics compares the measured resultant force and moment with the resultant expected from member weights and declared boundary loads. The residual is reported as a diagnostic: it can expose an unmodelled external load, an incorrect contact-to-port association, a capture outside the stable window, or solver noise.

A residual does not authorize statics to rescale or redistribute the measured loads. The measured loads remain the stiffness inputs, while the residual states how far the observed contact state is from the declared free-body model.

## Boundaries and failure modes

- A measured preload is not a `ContactRecord` and carries no strike impulse or pulse shape.
- The producer selects a stable pre-impact window; a transient contact peak is not static preload evidence.
- The contract has no Newton dependency and no knowledge of CUDA, Warp or solver substeps.
- A measurement whose group, interval or support-port identities do not match the authored contact set is rejected.
- The formal desktop 562 Hz load-removal measurement remains pending; this contract does not claim that measurement or change its status.
