# 01 Dependencies — contact refresh

## 14. Contact refresh within solver substeps

Newton's external collision pipeline normally builds a manifold once per physics
step and reuses it for every integration substep. Fine concave bulb threads need
a fresh manifold at the integration rate. The bulb environment enters
`deps/newton_contact_substeps.refresh_contacts_per_substep()` before constructing
the scene and leaves it after closing the scene, including failed construction.

The adapter changes the single-state external-contact substep loop only within
that scope. The surrounding step supplies the first manifold; subsequent
substeps rebuild contacts from the current state before integrating. Actuator
evaluation, control rate, solver timestep, material parameters and contact
geometry retain their declared values. Both CUDA graph capture and eager
execution use this loop. Other environments recover the original class
descriptor when the bulb environment closes.

This path requires a single-state solver with Newton external contacts. It
refuses incompatible solver modes rather than silently changing their state
buffering. It adds collision work at every solver substep; it does not claim a
performance improvement.

`tests/deps/test_newton_contact_substeps.py` verifies update order and restoration
on normal exit and failure. The measured threaded-state retreat in
`tests/integration/test_workbench_reset.py` checks physical support without
relaxing its position or tilt bounds. Regrip opening is separately checked in
`tests/integration/test_workbench_grip.py`.
