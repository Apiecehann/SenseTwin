"""Validate a pair of declared acoustic stocks against scene cuboids."""

from dataclasses import dataclass
import math

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)


@dataclass(frozen=True)
class Block:
    entity: str
    label: str
    material: str
    size: tuple
    mass: float
    fixed: bool


def declarations(cfg):
    contacts = getattr(cfg.sensors, "automatic_contacts", None)
    return getattr(contacts, "rigid_cuboids", ())


def _label(entity):
    return entity.prim_path.rsplit("/", 1)[-1]


def _size(spawn):
    from sensetwin.sim.backends import CuboidCfg, ColouredCuboidCfg

    if not isinstance(spawn, (CuboidCfg, ColouredCuboidCfg)):
        raise ValueError("acoustic stock needs a cuboid collider")
    size = tuple(spawn.size)
    if len(size) != 3 or not all(map(_positive, size)):
        raise ValueError("invalid cuboid dimensions")
    return size


def _positive(value):
    return math.isfinite(value) and value > 0


def _mass(spawn, size, stock):
    props = spawn.mass_props
    if props is None:
        raise ValueError("missing cuboid mass or density")
    rho = _density(stock)
    if props.density is not None and not math.isclose(props.density, rho):
        raise ValueError("inconsistent acoustic density")
    return _checked_mass(props, rho * math.prod(size))


def _density(stock):
    try:
        return resolve_si_material(stock).density_kg_m3
    except KeyError as exc:
        raise ValueError(f"unknown acoustic stock {stock!r}") from exc


def _checked_mass(props, expected):
    if props.mass is None and props.density is not None:
        return expected
    if not math.isclose(props.mass or 0, expected):
        raise ValueError("cuboid mass conflicts with acoustic material")
    return props.mass


def _fixed(spawn):
    if getattr(spawn.collision_props, "collision_enabled", False) is False:
        raise ValueError("missing or disabled cuboid collider")
    if getattr(spawn.rigid_props, "rigid_body_enabled", False) is False:
        raise ValueError("missing or disabled rigid body")
    return bool(spawn.rigid_props.kinematic_enabled)


def _block(scene, name, stock):
    entity = getattr(scene, name)
    spawn = entity.spawn
    size = _size(spawn)
    mass = _mass(spawn, size, stock)
    return Block(name, _label(entity), stock, size, mass, _fixed(spawn))


def _extra(scene, allowed):
    for name, entity in vars(scene).items():
        spawn = getattr(entity, "spawn", None)
        if name not in allowed and _collider(spawn):
            yield name


def _collider(spawn):
    return any(getattr(spawn, key, None) is not None for key in (
        "collision_props", "rigid_props", "usd_path"))


def blocks(cfg):
    rows = declarations(cfg)
    if not rows:
        return {}
    specimen, support = (_block(cfg.scene, *row) for row in rows)
    table = cfg.scene.table
    _size(table.spawn)
    if not _fixed(table.spawn):
        raise ValueError("acoustic table must be kinematic")
    labels = {specimen.label, support.label, _label(table)}
    _check_coverage(cfg.scene, specimen, support, labels)
    contact_mu(cfg, specimen.label, support.label)
    return dict(specimen=specimen, support=support)


def _check_coverage(scene, specimen, support, labels):
    if len(labels) != 3:
        raise ValueError("ambiguous acoustic labels")
    allowed = {specimen.entity, support.entity, "table", "robot"}
    extra = tuple(_extra(scene, allowed))
    if extra:
        raise ValueError(f"unbound acoustic bodies: {extra}")


def contact_mu(cfg, first, second):
    """Pair summary for the observation. Solver rows own actual drives."""
    rows = [cfg.contact_materials.get(f"*/{label}/*", {})
            for label in (first, second)]
    priority = max(row.get("priority", 0) for row in rows)
    if priority <= 0:
        raise ValueError("need a declared pair friction override")
    mu = max(row["mu"] for row in rows if row.get("priority") == priority)
    if not math.isfinite(mu) or mu < 0:
        raise ValueError("invalid pair friction")
    return mu


def install_rig(cfg):
    """Translate the world rig with the horizontal kit work surface."""
    from sensetwin.envs.cfg import SensorCfg
    from sensetwin.envs.kit_scene import TABLE_CENTRE, TABLE_SIZE
    from .acceptance_microphones import microphones

    table = cfg.scene.table
    if tuple(table.init_state.rot) != (0., 0., 0., 1.):
        raise ValueError("rotated table requires explicit receiver poses")
    dx, dy, dz = (a - b for a, b in zip(table.init_state.pos, TABLE_CENTRE))
    dz += (table.spawn.size[2] - TABLE_SIZE[2]) / 2
    entries = list(cfg.sensors.entries)
    for mic in microphones():
        x, y, z = mic.pose.position
        entries.append(SensorCfg(
            name=mic.id, kind="audio", role="observe", renderer="pbr",
            microphone_model="empirical_reference",
            bind="world", pos=(x + dx, y + dy, z + dz),
            rot=mic.pose.quaternion_xyzw))
    cfg.sensors.entries = tuple(entries)
