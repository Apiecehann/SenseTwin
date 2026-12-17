"""Shared authored granular scenes and public solver entry helper."""
import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.evidence.materials import material_name
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.granular_evidence import (
    solver_contacts,
)


def fixture(material="stone", radius=.008, source=160, bed=0):
    times = np.arange(90)/30.
    angles = np.interp(
        times, [0., .2, .75, 1.5, 2.2], [0., 0., 78., 78., 135.])
    samples = []
    for t, a in zip(times, np.deg2rad(angles)):
        c, s = np.cos(a), np.sin(a)
        samples.append(dict(
            time_s=t, rotation=[[c, 0, s], [0, 1, 0], [-s, 0, c]],
            contact=[0, 0, .07 if t == 0 else .26], width=.01))
    geometry = dict(
        material=material, radius=radius, cup_radius=.04, cup_height=.10,
        receiver_radius=.10, receiver_height=.06)
    scene = dict(simulation=dict(
        fps=30, particle_count=source+bed, source_count=source,
        bed_count=bed,
        settled_source_fill_height_fraction=.8 if source else 0.,
        settled_bed_fill_height_fraction=.65 if bed else 0.,
        source_geometry=geometry))
    return dict(
        scene=scene, samples=samples, row={}, metadata={},
        channels=[("granular", ("grains",))], times=times,
        watts=np.zeros(len(times)), joules=np.zeros(len(times)),
        arrivals=None)


def solve(data, duration=3., funnel=False, **obs_fields):
    material = data["scene"]["simulation"]["source_geometry"]["material"]
    grain = material_name(material) or {
        "bead": "ceramic", "sand": "mineral_stone", "sunflower": "seed_grain",
        "kidney": "bean_grain",
    }[material]
    obs_fields.setdefault("primary_material", grain)
    obs_fields.setdefault("secondary_material", "glass")
    obs = CausalSceneObservation(
        "granular_flow", duration, round(SR*duration), 3251, **obs_fields)
    if funnel:
        obs.scene_bodies = {
            "funnel_wall": dict(
                dims_m=(.08, .08, .08), center_m=(0, 0, .13)),
            "support": dict(
                dims_m=(.16, .16, .06), center_m=(0, 0, .03)),
        }
    return solver_contacts(obs, **data)
