# A04 blade and patty diagnostic

Run `$env:SENSETWIN_A04_PROBE='1'` followed by `.venv/Scripts/python.exe -m pytest -s tests/envs/test_a04_penetration.py` in PowerShell with CUDA and Xense available. This exercises the scripted variant zero preview with seed 42 and eager physics, without recording video. Exact contact times can vary.

```mermaid
flowchart LR
    Solver[Native solver distances] --> Join[Match captured solver rows per substep]
    Bench[Bench point evidence] --> Join
    Bench --> Audit[Existing zero response audit]
    Join --> Loads[Simultaneous compressive loads]
    Join --> Geometry[Blade frame gaps and normal reversals]
    Loads --> Report[Episode report]
    Geometry --> Report
    Audit --> Report
```

The probe reports zero-based control step and solver substep separately from the first rigid passivity deficit. It counts simultaneous blade–patty, blade–plate and patty–plate compression on the same plate. A negative signed gap indicates overlap even if no force acts.

The deepest gap is along the contact normal. A lateral gap can exceed blade thickness without crossing the blade. The probe flags compressed near-axial overlap deeper than the blade thickness and checks for a loaded patty-to-blade normal changing from downward to upward for the same collider pair. A reversal could follow motion around an edge, and a crossing between samples could leave no loaded contacts. Neither observation alone resolves tunnelling. The probe checks collision proxies, which omit the rendered bevels.

If the controller stops early, the report covers only completed intervals. Inspect the scripted outcome and rigid evidence even when a geometry assertion fails first. The opt-in test requires a successful transfer, verified loads, rigid passivity and passing geometry checks. The default CPU tests exercise the interpretation of synthetic contacts.
