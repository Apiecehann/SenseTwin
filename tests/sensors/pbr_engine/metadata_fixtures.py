"""Shared metadata evidence, physical fixtures, and rail builders."""
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pytest

import group_cases as cases
from fixtures import ROOT
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.evidence.friction_validation import (
    resolve_observation_contact,
)
from sensetwin.sensors.audio.pbr_engine.extraction.extract import (
    extract_scene_observation,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.presets import (
    PBRAcousticLibrary,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    SI_MATERIALS,
    resolve_si_material,
)


CASES = json.loads(
    (Path(__file__).parent / "data/p1_body_evidence.json").read_bytes())


def observation(body, points=None, **kwargs):
    kind, first, second = {
        "cup": ("open_vessel_chime", "aluminum", "steel"),
        "box": ("hollow_box_lid_tap", "thin_wood_shell",
                "vulcanized_rubber"),
        "wood": ("solid_block_slide_impact", "hardwood", "hardwood"),
        "nest": ("hollow_vessel_nesting", "stainless_steel",
                 "stainless_steel"),
        "mat": ("elastic_bounce", "elastic_rubber", "woven_textile_mat"),
        "roll": ("solid_sphere_roll_collide", "phenolic_sphere", "hardwood"),
        "guide": ("planar_guided_slide", "hardwood", "wood_medium"),
    }[body]
    if points is None:
        points = [(0., 0., 0.)]
    v = kwargs.pop("velocity", 1.)
    work = kwargs.pop("energy", .014)
    events = [DiscreteStrikeEvent(.005+idx*.12, work, v, .0003,
                                  math.hypot(x, y), z, x, y)
              for idx, (x, y, z) in enumerate(points)]
    defaults = dict(mass_kg=.10,
                    vessel_height_m=.155,
                    contact_kd=None,
                    support_length_m=1., slide_surface_material="hardwood")
    if body == "cup":
        defaults.update(mass_kg=.14, contact_kd=320.)
    defaults.update(kwargs)
    obs = CausalSceneObservation(kind, .45, int(.45*SR), 1234,
                                 primary_material=first,
                                 secondary_material=second, events=events,
                                 **defaults)
    resolve_observation_contact(obs)
    return obs


@pytest.fixture
def renderer():
    obj = PBRPhysicalRenderer.__new__(PBRPhysicalRenderer)
    obj.sdt_so = ReferenceSymbol()
    obj.native_batch = NativeBatch(obj.sdt_so)
    lib = PBRAcousticLibrary.__new__(PBRAcousticLibrary)
    lib._strip_cache = {
        m.scrape_strip: (np.sin(np.arange(1024)*.7), .00001394068, 1.)
        for m in SI_MATERIALS.values() if m.scrape_strip
    }
    lib._strip_grain_cache = {
        m.scrape_strip: (np.sin(np.arange(128)*.7), .0035)
        for m in SI_MATERIALS.values() if m.scrape_strip
    }
    obj.lib = lib
    return obj


def _rail_binding(spacing):
    """The slab, baseplate and bench of one measured rail fixture."""
    from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
        BodyContext,
        body_spec,
        contact_points,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.group.rail import (
        rail_binding,
    )
    wood = resolve_si_material("hardwood")
    board = BodyGeometrySpec(
        wood.name, "flat_plate", .45, (.24, .16, .018), .018,
        "rail_supported", rail_spacing_m=spacing,
        rail_radius_m=.008, flexural_modulus_pa=1.2e9,
        fixture_mass_kg=4.87, fixture_footprint_m=(.3, .23),
        fixture_thickness_m=.008, fixture_offset_m=(0., .1),
    )
    table = BodyGeometrySpec(wood.name, "flat_table", 34.56,
                             (1.2, .8, .05))
    context = BodyContext(
        geom=board, mat=wood, points=contact_points(board, None),
        support_table=table, resolved_contact=True, bound=True,
    )
    return rail_binding(body_spec(context), board, table, wood, .45)


def _rail_group(spacing):
    """The compiled bank of one measured rail fixture."""
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        compile_group_plan,
    )
    objects, holds = _rail_binding(spacing)
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    return plan.groups[0].compiled.bank


def _rail_slab_elastic_modes(bank):
    rows = [(hz, label.rsplit(":", 1)[-1])
            for hz, label in zip(bank.frequency_hz, bank.labels)
            if label.startswith("b.plate:plate_")]
    edges = [hz for hz, name in rows if name.startswith("plate_edge_")]
    bending = [hz for hz, name in rows if name.rsplit("_", 1)[-1].isdigit()]
    return edges+bending, edges


def _rail_tap_spec(spacing):
    """Compose the measured rail group without adding a direct striker bank."""
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        compile_group_plan,
        compose_group,
    )
    objects, holds = _rail_binding(spacing)
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    return compose_group(plan.groups[0].group)


def _rail_tap_event():
    """The captured center strike, now bound to its two authored ports."""
    measured = ContactRecord.measured(
        .02, (.06836, .0035, 37.25),
        (ContactRecord.sustained(.02, .0035, 19.53, 2.45e-6),
         ContactRecord.sustained(.02417, .005, 14.14, 2.45e-6),
         ContactRecord.sustained(.03250, .0005, 16.14, 2.45e-6)),
    )
    contact = replace(
        measured, port_b="b.plate.p0", normal=(0., 0., -1.),
    )
    return DiscreteStrikeEvent(
        .02, .0029426, v_impact_m_s=.04001, tau_c_s=.0003,
        rel_r_xy_m=.0002, rel_dz_m=.04, rel_dx_m=-.0002,
        contact=contact,
    )


def _rail_tap_observation(spacing):
    """The measured center tap as an authored assembly observation."""
    obs = observation(
        "wood", points=[(-.0002, 0., .04)], mass_kg=.318086,
        target_mass_kg=.44928, energy=.0029426, velocity=.04001,
        primary_shape="solid_cylinder", secondary_shape="flat_plate",
        primary_dims_m=(.025, .06, .025),
        secondary_dims_m=(.24, .16, .018),
        support_boundary_b="rail_supported",
        support_table_material="hardwood", table_dims_m=(1.2, .8, .05),
        primary_geometry_basis="physical_spec",
        secondary_geometry_basis="physical_spec",
        support_flexural_modulus_pa=1.2e9, rail_spacing_m=spacing,
        rail_radius_m=.008, fixture_mass_kg=4.87,
        fixture_footprint_m=(.3, .23), fixture_thickness_m=.008,
        fixture_offset_m=(0., .1), reduced_contact_radius_m=.018)
    event = _rail_tap_event()
    obs = replace(
        obs, mechanism_kind="assembly_impact",
        assembly_spec=_rail_tap_spec(spacing),
        primary_material="aluminum", secondary_material="hardwood",
        events=[event],
    )
    return obs, event


def _rail_tap_contact(_renderer, spacing):
    """Measured force inputs; pulse reconstruction stays independent."""
    from rail_tap_reference import TapContact

    _, event = _rail_tap_observation(spacing)
    return TapContact(*event.measured_load)


def extracted(tmp_path, index, poses, events):
    case = CASES[index]
    selection = "C"
    pair = case["spec"]["variants"][selection]
    times = np.arange(len(poses))/100
    evidence = {}
    for name, document in (
            ("spec", case["spec"]),
            ("protocol", case["protocols"][selection])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(document))
        evidence[name+"_json"] = path
    evidence["states_npz"] = tmp_path/"states.npz"
    np.savez(evidence["states_npz"], poses_xyzw=poses, fps=100.,
             object_order=["specimen", "support"])
    drv = tmp_path/"driver.npz"
    np.savez(drv, times=times, power_w=np.ones(len(times))*.01,
             events_json=json.dumps(dict(
                 power_source=pair["power_source"], events=events)))
    return extract_scene_observation(
        dict(variant=selection, driver=drv, evidence_files=evidence,
             scene_channels=case["channels"][selection]),
        dict(canonical=tmp_path, contacts=tmp_path), len(times)/100)


def extracted_contact(channels, *, work, speed, mass, target_mass=.065, protocol=None,
                      mount=None, config=None, rolling=False):
    """Small physical driver with the same metadata entry points as the batch renderer."""
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        events = [{"time_s": .27, "energy_j": work, "v_impact_m_s": speed}]
        driver = folder/"driver.npz"
        np.savez(driver, times=[0., .04, .24, .44], power_w=[0., .153 if rolling else 0., 0., 0.],
                 events_json=json.dumps({"events": events}))
        spec = {"specimen": {"mass_kg": mass}, "support": {"mass_kg": target_mass}}
        config = config or {"scene": {
            "specimen": {"shape": "solid_block", "spawn": {}},
            "support": {"shape": "solid_block", "spawn": {}},
        }}
        if mount is not None:
            spec["mount"] = {"damping_ns_m": mount}
        evidence = {}
        for name, doc in (("spec", spec), ("variant", {"protocol": protocol or {}}), ("config", config or {})):
            path = folder/(name+".json")
            path.write_text(json.dumps(doc), encoding="utf-8")
            evidence[name+"_json"] = str(path)
        return extract_scene_observation({"driver": str(driver), "scene_channels": channels,
                                          "evidence_files": evidence},
                                         {"canonical": tmp, "contacts": tmp}, .45)


def guided_observation(mode, moving, surface):
    n = SR//2
    obs = CausalSceneObservation(
        "planar_guided_slide", n/SR, n, 123, primary_material=moving,
        secondary_material=surface, slide_submode=mode, support_length_m=.35,
        load_n_48k=np.full(n, 3.), slip_speed_48k=np.full(n, .12))
    resolve_observation_contact(obs)
    return obs
