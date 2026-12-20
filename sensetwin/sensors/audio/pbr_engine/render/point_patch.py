"""Continuous stationary point trial with a calibrated replacement load."""

from dataclasses import dataclass
from math import isclose

import numpy as np

from ..core.constants import SR
from ..physics.micro_opening import Measurement
from ..physics.modal_patch import Foundation, History
from ..physics.prefix_balance import Contact, Trial, advance
from .modal_patch import Site, prepare, resolve
from .point_motion import readout
from .point_trial import Scene, Verified, _opening, _points, _span, fixed_step


@dataclass(frozen=True)
class PatchSeries:
    """End gaps by (capture index, substep), including quiet substeps."""

    site: Site
    opening_gap_m: float
    measurements: dict[tuple[int, int], Measurement]


@dataclass(frozen=True)
class PatchResult(Verified):
    site: Site
    scene: Scene
    history: History


def _site(patches, scenes):
    if not isinstance(patches, PatchSeries):
        raise ValueError("missing patch series")
    site = patches.site
    if not isinstance(site, Site) or not isinstance(site.law, Foundation):
        raise ValueError("missing calibrated site or foundation")
    return _stationary(site, scenes)


def _stationary(site, scenes):
    if set(scenes) != {site.world} or scenes[site.world].motion is not None:
        raise ValueError("expected one stationary patch scene")
    return scenes[site.world]


def _gap(previous, patches, scene):
    if previous is None:
        if not patches.opening_gap_m >= 0.:
            raise ValueError("expected initially uncompressed patch")
        return patches.opening_gap_m
    return _resume(previous, patches.site, scene)


def _resume(previous, site, scene):
    if not isinstance(previous, PatchResult):
        raise ValueError("missing previous patch history")
    if previous.scene is not scene or previous.site != site:
        raise ValueError("changed patch scene or calibration")
    return previous.history.gap_m


def _impulse(normals, index, data, site):
    points = normals.binding.clock[index].points
    if not points:
        return 0.
    if len(points) != 1 or points[0].status != "normal_only":
        raise ValueError("expected one isolated normal point")
    point = points[0]
    _match(site, point, normals.refs.get(point.ordinal))
    _geometry(site, data, point.ordinal)
    increment, = normals.capture.steps[index].increments
    return increment.impulse_ns


def _match(site, point, refs):
    if (point.world, point.shapes, refs) != (site.world, site.shapes,
                                              site.refs):
        raise ValueError("mismatched patch region or ports")


def _geometry(site, data, ordinal):
    point = data["point_world_m"][ordinal]
    normal = data["normal_a_to_b"][ordinal]
    if (tuple(point), tuple(normal)) != (site.point_world_m,
                                         site.normal_a_to_b):
        raise ValueError("changed patch position or orientation")
    _normal_load(data, ordinal, normal)


def _normal_load(data, ordinal, normal):
    force = data["force_on_body0_world_n"][ordinal]
    torque = data["torque_on_body0_contact_nm"][ordinal]
    if np.any(torque) or np.any(np.cross(force, normal)):
        raise ValueError("expected purely normal patch load")
    if not force @ normal < 0.:
        raise ValueError("expected compression")


def _measurement(patches, normals, index, data, span):
    key = normals.binding.sample_index, index
    item = patches.measurements.get(key)
    _grid(item, span)
    impulse = _impulse(normals, index, data, patches.site)
    if not isclose(item.impulse_ns, impulse, rel_tol=1.e-12):
        raise ValueError("patch impulse differs from capture")
    return item


def _grid(item, span):
    if not isinstance(item, Measurement):
        raise ValueError("missing patch measurement")
    if item.samples != span.stop - span.start or item.dt_s != 1 / SR:
        raise ValueError("patch measurement off playback grid")


def _claims(history, site, state, step):
    start, end = np.maximum(history.depth_m[[0, -1]], 0.)
    factor = .5 * site.law.stiffness
    stored = dict(state.compression).get(site.event, 0.)
    if not isclose(stored, factor * start**2, rel_tol=1.e-10):
        raise ValueError("discontinuous patch storage")
    if end and not step.points:
        raise ValueError("unobserved patch compression")
    return tuple((site.event, Contact(factor * end**2)) for _ in step.points)


def advance_point(batch, normals, index, previous, patches):
    binding = normals.binding
    scenes = normals.scenes
    if patches is None:
        if isinstance(previous, PatchResult):
            raise ValueError("missing patch continuation")
        return fixed_step(batch, binding, index, binding.original_rows,
                          scenes, previous=previous, normals=normals)
    scene = _site(patches, scenes)
    site = patches.site
    gap = _gap(previous, patches, scene)
    step = binding.clock[index]
    data = _points(binding, step)
    span = _span(data, step)
    item = _measurement(patches, normals, index, data, span)
    prepared = prepare(scene, site)
    basis = prepared.basis
    state, initial = _opening(step, basis, previous)
    history, result, drives = resolve(batch, prepared, initial, gap, item)
    claims = _claims(history, site, state, step)
    trial = Trial(index, step.end_s, result.banks, claims)
    final = advance(state, binding, trial)
    audio, pressure, pending, geometry, weighted = readout(
        batch, basis, span, drives, initial, result, scenes, previous)
    return PatchResult(span, final, result, drives, basis, audio, pressure,
                       0., geometry, state, trial, pending, site, scene,
                       history, weighted=weighted)
