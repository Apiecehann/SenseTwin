"""The flat-plate scene reproduces the legacy bank and modal render."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.core.shapes import SUPPORT_BOUNDARIES
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import graph
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.face_value import (
    value as face_value,
)
from sensetwin.sensors.audio.pbr_engine.physics.faces import panel
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_is_clamped,
    _plate_modal_mass,
    _table_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PlateProfile,
    compile_assembly,
    flat_plate_scene,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_A, _B, _T = 0.4, 0.2, 0.002
_POINTS = ((0.0, 0.0, 0.0), (0.1, 0.05, 0.0))


def _reference(support, points, resolved, material="steel"):
    """The retained analytical plate frequency and drive calibration."""
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * _A * _B * _T
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, (_A, _B, _T), _T, support
    )
    modes = list(_table_modes(mat, geom))
    weights = np.array([
        1.0 if resolved else 1.0/(m*n)**2 for m, n, _ in modes
    ])
    weights /= weights.sum()
    corner = mat.wave_speed_m_s/(2*max(_A, _B)*np.sqrt(
        2*(1+mat.poisson)))
    frequencies = np.array([hz for _, _, hz in modes])
    weights /= 1+(frequencies/corner)**2
    weights /= weights.sum()
    boundary = "clamped" if _plate_is_clamped(geom) else "supported"
    phi = np.array([
        [face_value(panel((_A, _B), (m, n), boundary), point, 0.0)
         for point in points]
        for m, n, _ in modes
    ]).T
    modal_mass = np.array([
        _plate_modal_mass(geom, mass, m, n) for m, n, _ in modes
    ])
    pickups = phi*.5*np.sqrt(weights*modal_mass/mass)
    return mat, SimpleNamespace(
        mass_kg=modal_mass,
        frequency_hz=frequencies,
        per_event_pickup_gains=pickups,
    )


def _scene(support, points, resolved, material="steel"):
    return compile_assembly(flat_plate_scene(
        material=material, dims_m=(_A, _B, _T), thickness_m=_T,
        support=support, points=points, resolved_contact=resolved,
    )).bank


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


@pytest.mark.parametrize(("support", "resolved"), [
    ("free", False),
    ("table_resting", False),
    ("fixed_static", True),
    ("edge_clamped", True),
    ("wire_rack", False),
    ("rail_supported", False),
    ("nested_in_vessel", False),
])
def test_flat_plate_scene_keeps_legacy_modes_and_ports(support, resolved):
    """The graph plate keeps the legacy frequencies and port normalization.

    Radiation is now the coherent Rayleigh aperture, so the legacy real gain
    and its RT60 are intentionally no longer the parity target.
    """
    mat, legacy = _reference(support, _POINTS, resolved)
    bank = _scene(support, _POINTS, resolved)
    mass = legacy.mass_kg
    np.testing.assert_allclose(
        bank.frequency_hz, legacy.frequency_hz, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        np.abs(bank.per_event_pickup_gains*np.sqrt(mass)[None, :]),
        np.abs(legacy.per_event_pickup_gains), rtol=1.0e-12, atol=1.0e-15,
    )
    assert np.any(np.abs(bank.radiation_gain) > 0.0)


@pytest.mark.parametrize("support", ["free", "table_resting", "fixed_static"])
def test_flat_plate_scene_renders_finite_complex_pressure(support):
    mat = resolve_si_material("steel")
    bank = _scene(support, _POINTS, support == "fixed_static")
    scene_audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(scene_audio))
    assert float(np.max(np.abs(scene_audio))) > 0.0


def test_flat_plate_scene_keeps_legacy_wood_modes_and_ports():
    _, legacy = _reference("free", _POINTS, False, material="hardwood")
    bank = _scene("free", _POINTS, False, material="hardwood")
    mass = legacy.mass_kg
    np.testing.assert_allclose(
        bank.frequency_hz, legacy.frequency_hz, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        np.abs(bank.per_event_pickup_gains*np.sqrt(mass)[None, :]),
        np.abs(legacy.per_event_pickup_gains), rtol=1.0e-12, atol=1.0e-15,
    )


def test_flat_plate_scene_radiation_stays_within_the_budget():
    bank = _scene("free", _POINTS, False)
    mat = resolve_si_material("steel")
    structural = (mat.loss_factor_eta
                  * (np.maximum(bank.frequency_hz, 1.0) / 250.0)
                  ** mat.eta_freq_exp)
    radiated = bank.loss_eta - structural
    assert np.all(radiated >= 0.0)
    assert np.all(radiated <= bank.loss_eta)


def test_flat_plate_scene_damping_is_structural_plus_the_aperture():
    """The profile sets boundary loss; the aperture sets the radiated share."""
    spec = flat_plate_scene(
        material="steel", dims_m=(_A, _B, _T), thickness_m=_T,
        support="free", points=_POINTS,
    )
    profile = spec.elements[0].profile
    mat = resolve_si_material("steel")
    bank = compile_assembly(spec).bank
    material_eta = (mat.loss_factor_eta
                    * (np.maximum(bank.frequency_hz, 1.0) / 250.0)
                    ** mat.eta_freq_exp)
    structural = (material_eta + profile.boundary_eta) * profile.damping_scale
    radiated = bank.loss_eta - structural
    assert np.all(radiated >= 0.0)
    receiving = (2.0 * np.abs(bank.radiation_gain) ** 2
                 / (AIR_IMPEDANCE * bank.frequency_hz))
    assert not np.allclose(radiated, receiving, rtol=1.0e-6, atol=1.0e-14)


def test_every_body_boundary_has_a_plate_rule():
    """The plate template accepts the whole boundary vocabulary of a body."""
    for support in sorted(SUPPORT_BOUNDARIES):
        spec = flat_plate_scene(
            material="steel", dims_m=(_A, _B, _T), thickness_m=_T,
            support=support,
        )
        assert spec.elements[0].boundary in {"clamped", "free"}
        assert compile_assembly(spec).bank.frequency_hz.size > 0


def test_flat_plate_scene_rejects_an_unknown_boundary():
    with pytest.raises(ValueError, match="not supported"):
        flat_plate_scene(support="floating")


def test_flat_plate_scene_is_one_plate_node():
    spec = flat_plate_scene()
    assert len(spec.elements) == 1
    assert spec.elements[0].kind == "plate"
    assert spec.elements[0].profile is not None


def test_a_plate_profile_is_rejected_on_another_element_kind():
    element = ElementSpec(
        "shell", "shell", "hardwood", (0.1, 0.2, 0.003),
        boundary="free", thickness_m=0.003, profile=PlateProfile(),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_plate_profile_rejects_a_negative_loss():
    with pytest.raises(ValueError):
        PlateProfile(boundary_eta=-1.0)


def test_framework_modules_do_not_import_scene_templates():
    root = Path(graph.__file__).resolve().parent
    for name in ("assemble.py", "elements.py", "spec.py", "model.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert "from .scenes" not in source
        assert "from .scene_box" not in source
        assert "from .scene_vessel" not in source
        assert "from .scene_bowl" not in source
        assert "from .scene_solid" not in source
        assert "from .scene_rod" not in source
        assert "from .scene_tread" not in source
        assert "from .scene_porous" not in source
        assert "from .scene_wall" not in source
        assert "from .scene_layer" not in source
        assert "from .scene_rail" not in source
        assert "import .scenes" not in source
        assert "import .scene_box" not in source
        assert "import .scene_vessel" not in source
        assert "import .scene_bowl" not in source
        assert "import .scene_solid" not in source
        assert "import .scene_rod" not in source
        assert "import .scene_tread" not in source
        assert "import .scene_porous" not in source
        assert "import .scene_wall" not in source
        assert "import .scene_layer" not in source
        assert "import .scene_rail" not in source


def test_framework_modules_do_not_name_scene_templates():
    root = Path(graph.__file__).resolve().parent
    names = (
        "assemble.py", "elements.py", "spec.py", "model.py",
        "element_plate.py", "junctions.py", "plate_profile.py",
        "plate_calibration.py", "contact_profile.py",
        "element_circular_plate.py", "element_cap.py",
        "element_solid.py", "element_rod.py", "element_beam.py",
        "element_thick_plate.py", "element_porous.py", "element_wall.py",
        "element_air_column.py", "element_layer.py",
        "layer_profile.py",
    )
    scenes = ("flat_plate", "flat_table", "guitar_body",
              "sealed_box_lid", "double_panel", "box_scene", "closed_box",
              "closed_hollow_box",
              "backed_rubber_scene", "backed_rubber",
              "loaded_porous_scene", "loaded_porous",
              "rail_scene", "rail_supported",
              "vessel_scene", "open_vessel", "bowl_scene",
              "solid_block_scene", "solid_sphere_scene",
              "solid_block", "solid_sphere",
              "wire_rack_scene", "solid_cylinder_scene",
              "stair_tread_scene", "wire_rack", "solid_cylinder",
              "stair_tread", "porous_pad_scene", "wall_scene")
    # The cap element must name the legacy shape ``thin_bowl_shell`` to
    # reuse the shell kernel, so the scene object name is not a token.
    for name in names:
        source = (root / name).read_text(encoding="utf-8")
        for scene in scenes:
            assert scene not in source, f"{name} names {scene}"
