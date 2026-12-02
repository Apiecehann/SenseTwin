"""What this process *provides*, earned from what the probe found.

A capability string is how a task states what it needs, so it has to follow from a fact rather than from a spelling:
:func:`capabilities` is the one place one is published, and each gate in it resolves a name through the pin table
rather than looking a distribution up raw. It is separate from the description it reads (:mod:`deps.facts_model`)
because it is a decision about a machine, while a description is only an observation of one.
"""

from __future__ import annotations

from sensetwin.sim.install.facts_model import RENDERER_PINS, RuntimeFacts, RuntimeProfile
from sensetwin.sim.install.pins import pin_for


def capabilities(facts: RuntimeFacts, profile: RuntimeProfile | None = None) -> frozenset[str]:
    """Returns the capability strings this process provides, given what a run asked for.

    Capability strings are how a task says what it needs (``tasks.cfg.MetaCfg.requires``, a camera group's
    ``requires``), so they have to be *earned* here and not merely spelled: each one below is a fact the probe
    established. A string nobody can produce is worse than no string at all, because a spec that names one would be
    refused forever.

    Args:
        facts: What the probe found.
        profile: The run's slice. Defaults to the profile's own defaults, which is the warp tier a run renders with.

    Returns:
        The capability strings.
    """
    chosen = profile if profile is not None else RuntimeProfile()
    found: set[str] = set()

    def usable(dist: str) -> bool:
        """Returns whether a declared distribution is present.

        The name is resolved **through the pin table** rather than looked up raw, so a gate that names something the
        declaration does not have is a ``KeyError`` on the first probe instead of a capability that quietly stops
        being published. That is exactly what happened when cuRobo's pin was corrected to the distribution it really
        is: ``features_ok("curobo")`` went on looking for a key nothing wrote any more, and the capability set went
        from 14 to 13 with no test noticing.
        """
        entry = facts.distributions.get(pin_for(dist).dist)
        return bool(entry is not None and entry.present)

    def features_ok(dist: str) -> bool:
        """Returns whether a declared distribution is present with every feature it promises resolving."""
        entry = facts.distributions.get(pin_for(dist).dist)
        return bool(entry is not None and entry.present and not entry.features_missing)

    if facts.usd:
        found.add("usd")
    if facts.cuda_available:
        found.add("cuda")
    if usable("newton") and usable("warp-lang") and usable("isaaclab_newton"):
        found.add("newton.mjwarp")
    if features_ok("newton") and usable("isaaclab_newton"):
        found.add("newton.hydroelastic")
    if usable("isaaclab_experimental"):
        found.add("env.warp.manager")
        found.add("env.warp.direct")
        found.add("env.warp.mdp")
    if usable("isaaclab_newton"):
        found.add("sensor.contact")
    if features_ok("isaaclab_contrib"):
        # Earned rather than spelled: a gel pad is a volumetric soft body, and the feature this stands on is the coupled
        # MJWarp + VBD manager that integrates one beside rigid bodies (`deps/pins.py`, isaaclab_contrib's features). A
        # machine whose vendored checkout cannot import it has no pad however a sheet is written.
        found.add("sensor.tactile")
    if usable("rerun-sdk"):
        found.add("rerun")
    if features_ok("nvidia-curobo"):
        found.add("curobo")
    if usable("cuda-core"):
        found.add("planner.cuda")

    # A model file is a *source* format, so "this box can load a URDF" is a fact about a converter being importable
    # rather than about USD being there: the conversion is what makes the format exist for this stack at all
    # (docs/03-assets §6). Both strings are keyed by the pin that provides them, so a machine without the converter refuses a
    # task that names one instead of failing somewhere inside its scene build.
    for fmt, dist in (("urdf", "urdf-usd-converter"), ("mjcf", "mujoco-usd-converter")):
        if features_ok(dist):
            found.add(f"model.{fmt}")

    # The camera strings are the renderer's own, and the renderer needs the device: the ray tracer reads Newton's
    # model, so a run with no CUDA device has no renderer and no camera data types at all. That is what makes a task's
    # `requires=("camera.depth",)` a real check rather than a spelling.
    if facts.cuda_available:
        for renderer, dist in RENDERER_PINS.items():
            if pin_for(dist).app and not facts.app_running:
                # An app-backed backend is this process's only once the process is inside the app, whatever the machine
                # has installed: the class resolves from the path either way, and it draws through a running
                # application (`deps.app`).
                continue
            if features_ok(dist):
                found.add(f"renderer.{renderer}")
        for kind in chosen.data_types():
            found.add(f"camera.{kind}")
    for name in chosen.visualizers:
        found.add(f"visualizer.{name}")
    return frozenset(found)
