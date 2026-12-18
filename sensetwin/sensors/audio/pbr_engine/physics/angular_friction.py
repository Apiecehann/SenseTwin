"""Convert angular dissipation to equivalent material surface excitation."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Surface:
    radius: float
    roughness: float
    compliance: float

    def speed(self, kind, omega, load):
        # Rolling traverses body curvature, spin traverses a Hertz patch.
        radius = self.radius
        if kind == "spin":
            radius = np.cbrt(0.75 * load * radius * self.compliance)
        return omega * radius

    def cutoff(self, speed):
        return speed / (2 * np.pi * self.roughness)


def surface(objects, source):
    from ..material.si.catalog import resolve_si_material

    a, b = (_port(objects, ref) for ref in (source.port_a, source.port_b))
    materials = [resolve_si_material(item[1]) for item in (a, b)]
    return Surface(
        min(a[0], b[0]),
        np.hypot(*(mat.surface_roughness_m for mat in materials)),
        sum(1 / mat.contact_modulus_pa for mat in materials))


def _port(objects, reference):
    member, _, ref = reference.partition(".")
    element, _, name = ref.rpartition(".")
    obj = next(obj for obj in objects if obj.id == member)
    body = next(e for e in obj.spec.elements if e.id == element)
    port = next(p for p in body.ports if p.id == name)
    radius = port.radius_m or port.footprint_radius_m
    return radius or min(body.dims_m) / 2, body.material


def excitation(contact, row, kind):
    power = getattr(row, kind + "_power_w")
    omega = getattr(row, kind + "_speed_rad_s")
    speed = contact.speed(kind, omega, row.normal_load_n)
    if np.any((power > 0) & (speed <= 0)):
        raise ValueError(f"Powered {kind} requires angular motion")
    force = np.divide(power, speed, out=np.zeros_like(speed, dtype=float),
                      where=speed > 0)
    return power, speed, force


def tangent(normal):
    """Pick a stable tangent when angular telemetry has magnitude only."""
    basis = np.eye(3)[np.argmin(np.abs(normal), axis=-1)]
    vector = np.cross(normal, basis)
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)
