"""Builds one batched Newton scene for a Sim2Real Bench task."""

from __future__ import annotations

import os
from typing import Any

from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import get_current_stage
from isaaclab_experimental.envs.interactive_scene_warp import (
    InteractiveSceneWarp,
)

from sensetwin.envs.kit import bind_sensors, table_cfg
from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_LEFT_BASE_POS,
    ALOHA2_LEFT_BASE_YAW,
    ALOHA2_RIGHT_BASE_POS,
    ALOHA2_RIGHT_BASE_YAW,
    ALOHA2_TABLE_POS,
    ALOHA2_TABLE_SIZE,
    install_aloha2_workcell,
)
from sensetwin.envs.sim2real_bench.harness import (
    hide_sensor_guides,
    make_aloha_cfg,
    make_franka_robotiq_cfg,
)
from sensetwin.envs.sim2real_bench.mesh_kit import install_lab_studio
from sensetwin.envs.sim2real_bench.servos import (
    AlohaBimanualServo,
    FrankaRobotiqServo,
)
from sensetwin.sim.backends import (
    AssetBaseCfg,
    DomeLightCfg,
    InteractiveSceneCfg,
    configclass,
)


def build_benchmark_scene(
    task: Any,
    cfg: Any,
) -> tuple[Any, Any, Any]:
    """Creates the simulation, batched scene and robot servo."""
    variant_id = int(cfg.benchmark_variant_id)
    entities = _entities(task, variant_id)
    attrs = _base_attrs(task, cfg, entities)
    annotations = {name: Any for name in attrs}
    scene_cls = configclass(
        type(
            f"Scene_{task.task_id}",
            (InteractiveSceneCfg,),
            {"__annotations__": annotations, **attrs},
        )
    )
    scene_cfg = scene_cls(
        num_envs=int(cfg.scene.num_envs),
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )
    bind_sensors(scene_cfg, cfg.sensors, update_period=1.0 / 30.0)
    _bind_pads(cfg)
    sim = SimulationContext(cfg.sim)
    scene = InteractiveSceneWarp(scene_cfg)
    scene.benchmark_entity_names = tuple(entities)
    scene.benchmark_entity_cfgs = entities
    scene.benchmark_variant_id = variant_id
    _request_contact_attributes()
    sim.reset()
    scene.reset()
    _initialise_contacts()
    _reset_robot_targets(scene, task.robot_mode)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(0.0)
    hide_sensor_guides(
        sim.physics_manager.get_model(),
        sim.physics_manager.get_state_0(),
    )
    _install_studio(task, scene)
    servo = _servo(scene, task.robot_mode)
    if profile := getattr(task, "robot_profile", None):
        profile.configure_servo(servo)
    return sim, scene, servo


def _bind_pads(cfg: Any) -> None:
    """Registers the gel pads a tactile entry declares, before the model is built.

    The Bench config is not the last word on sensors: the collector's sensor
    factory (or a config file) can replace ``cfg.sensors`` after
    :func:`benchmark_cfg` returned, and a pad has to exist as physics before the
    scene does. This is the same last-moment rule the task scene builder applies
    (``envs.scenes.construction``), restated because the Bench scene is built
    here rather than there.
    """
    specs = cfg.sensors.pads()
    if not specs:
        return
    from sensetwin.sensors.tactile.backends.newton_pad import (
        bind_pads,
        pad_physics_matches,
        pad_solver,
    )

    if not pad_physics_matches(cfg.sim.physics, cfg.sensors.pad_coupling):
        cfg.sim.physics = pad_solver(
            cfg.sim.physics,
            coupling=cfg.sensors.pad_coupling,
        )
    bind_pads(specs, coupling=cfg.sensors.pad_coupling)


def _entities(task: Any, variant_id: int) -> dict[str, Any]:
    if task.build_entities_variant is not None:
        return task.build_entities_variant(int(variant_id))
    return task.build_entities()


def _base_attrs(
    task: Any,
    cfg: Any,
    entities: dict[str, Any],
) -> dict[str, Any]:
    table = table_cfg()
    _configure_table(table, task.robot_mode)
    attrs: dict[str, Any] = {
        "table": table,
        "light": AssetBaseCfg(
            prim_path="/World/Light",
            spawn=DomeLightCfg(
                color=(0.92, 0.94, 0.98),
                intensity=550.0,
            ),
        ),
    }
    tactile_kind = _tactile_type(cfg)
    use_tactile = (
        tactile_kind != "none"
        and task.modality in ("tactile", "omni")
    )
    if task.robot_mode == "franka_robotiq":
        attrs["robot"] = make_franka_robotiq_cfg(
            "{ENV_REGEX_NS}/Robot",
            tactile=use_tactile,
            tactile_type=tactile_kind,
        )
    else:
        attrs["robot_left"] = make_aloha_cfg(
            "{ENV_REGEX_NS}/RobotLeft",
            ALOHA2_LEFT_BASE_POS,
            ALOHA2_LEFT_BASE_YAW,
            tactile=use_tactile,
            tactile_type=tactile_kind,
        )
        attrs["robot_right"] = make_aloha_cfg(
            "{ENV_REGEX_NS}/RobotRight",
            ALOHA2_RIGHT_BASE_POS,
            ALOHA2_RIGHT_BASE_YAW,
            tactile=use_tactile,
            tactile_type=tactile_kind,
        )
    if profile := getattr(task, "robot_profile", None):
        profile.configure(attrs)
    attrs.update(entities)
    return attrs


def _configure_table(table: Any, robot_mode: str) -> None:
    if robot_mode == "aloha_bimanual":
        table.spawn.size = ALOHA2_TABLE_SIZE
        table.init_state.pos = ALOHA2_TABLE_POS
    else:
        table.spawn.size = (0.96, 1.44, 0.05)
        table.init_state.pos = (0.34, 0.0, -0.025)


def _tactile_type(cfg: Any) -> str:
    robot = str(getattr(cfg, "robot", "")).lower()
    if "xense" in robot:
        return "xense"
    if "gelsight" in robot:
        return "gelsight"
    for entry in cfg.sensors.pad_entries():
        pad = str(entry.pad).lower()
        if "xense" in pad:
            return "xense"
        if "gelsight" in pad:
            return "gelsight"
    return "none"


def _servo(scene: Any, robot_mode: str) -> Any:
    if robot_mode == "franka_robotiq":
        return FrankaRobotiqServo(scene["robot"], dt=1.0 / 30.0)
    return AlohaBimanualServo(
        scene["robot_left"],
        scene["robot_right"],
        dt=1.0 / 30.0,
    )


def _reset_robot_targets(scene: Any, robot_mode: str) -> None:
    names = (
        ("robot",)
        if robot_mode == "franka_robotiq"
        else ("robot_left", "robot_right")
    )
    for name in names:
        robot = scene[name]
        robot.write_joint_state_to_sim(
            robot.data.default_joint_pos,
            robot.data.default_joint_vel,
        )
        robot.set_joint_position_target(robot.data.default_joint_pos)


def _request_contact_attributes() -> None:
    from isaaclab_newton.physics import NewtonManager

    NewtonManager.request_extended_contact_attribute("force")
    NewtonManager._report_contacts = True


def _initialise_contacts() -> None:
    from isaaclab_newton.physics import NewtonManager

    NewtonManager._report_contacts = True
    if NewtonManager.get_contacts().force is None:
        NewtonManager._initialize_contacts()


def _install_studio(task: Any, scene: Any) -> None:
    stage = get_current_stage()
    origin = scene.env_origins[0].tolist()
    common_dual = task.robot_mode == "aloha_bimanual" and os.getenv("SENSETWIN_COLLECT_CONTACTS") == "1"
    if common_dual:
        # Only the visual workcell changes. The original bases, physics table and
        # task-specific clearance evaluator stay in the ALOHA frame.
        install_lab_studio(
            stage, origin, robot_mode=task.robot_mode,
            dual_mounts=(ALOHA2_LEFT_BASE_POS, ALOHA2_RIGHT_BASE_POS),
        )
    elif task.robot_mode == "aloha_bimanual":
        install_aloha2_workcell(stage, origin)
    else:
        install_lab_studio(stage, origin, robot_mode=task.robot_mode)
    # D06's locked light_workcell only sets the dome and two ALOHA cage
    # lights. The shared studio supplies all three. Retain every physical hook.
    hook = task.post_scene_hook
    custom_aloha_lights = (
        common_dual
        and task.task_id == "3d_06_bimanual_pen_capping"
        and getattr(hook, "__name__", "") == "light_workcell"
        and getattr(hook, "__module__", "").endswith(".d06_control")
    )
    if hook is not None and not custom_aloha_lights:
        hook(stage)
    from .benchmark_render import studio_exposure_ev

    if ev := studio_exposure_ev():
        _adjust_lights(stage, ev)


def _adjust_lights(stage: Any, ev: float) -> None:
    """Apply a fixed exposure offset once, preserving the lighting ratios."""
    from pxr import UsdLux

    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            attr = UsdLux.LightAPI(prim).GetExposureAttr()
            attr.Set(float(attr.Get() or 0.0) + ev)
