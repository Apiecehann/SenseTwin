"""Derived arm / Robotiq assemblies (docs/03-assets §7)."""

from pathlib import Path

from sensetwin.assets.cache import cache_root
from sensetwin.assets.models import converted_usd_path
from sensetwin.assets.registry import require


def fr3_arm_usd() -> str:
    """Return converted USD path for official Franka Research 3 (FR3) URDF + visual/collision meshes."""
    root = cache_root()
    out_dir = root / "models" / "franka-fr3-urdf-v1"
    usda = out_dir / "fr3.usda"
    if usda.is_file():
        return str(usda.resolve())
    from sensetwin.paths import REPO_ROOT as repo_root
    fr3_dir = repo_root / "assets" / "franka_fr3"
    local_urdf = fr3_dir / "fr3_local.urdf"
    if not local_urdf.is_file():
        raw_urdf = fr3_dir / "fr3.urdf"
        if not raw_urdf.is_file():
            raise FileNotFoundError(
                f"Missing official FR3 URDF at {raw_urdf}; expected assets/franka_fr3/fr3.urdf + meshes"
            )
        local_urdf.write_text(
            raw_urdf.read_text(encoding="utf-8").replace("package://franka_emika_panda/", ""),
            encoding="utf-8",
        )
    from sensetwin.sim.backends.models import convert_model

    return convert_model(
        local_urdf,
        out_dir,
        comment="Official Franka Research 3 (FR3) from real lab franka_description",
    )


def robotiq_robot_usd(arm: str) -> str:
    require("menagerie_robotiq", what="Robotiq 2F-85")
    root = cache_root()
    source = root / "menagerie_robotiq/robotiq_2f85/2f85.xml"
    hand = converted_usd_path(source)
    from sensetwin.robots.assembly.robotiq import compose_robotiq

    if arm in ("franka", "fr3"):
        body = Path(fr3_arm_usd())
        destination = root / "models" / "robot-composites" / "fr3-robotiq-v1.usdc"
        if destination.is_file():
            return str(destination)
        return compose_robotiq(body, hand, destination, arm="fr3")
    if arm == "flexiv":
        require("embodied_robots", what=arm + " arm")
        body = root / "embodied_robots/robobench/robots/assets/rizon4/flexiv_rizon4.usd"
        destination = root / "models" / "robot-composites" / f"{arm}-robotiq-v6.usda"
        if destination.is_file():
            return str(destination)
        return compose_robotiq(body, hand, destination, arm=arm)
    raise ValueError(f"unknown arm {arm!r}")


def gelsight_robot_usd(arm: str = "franka") -> str:
    """Return USD path for FR3+Robotiq or ALOHA 2 + dual GelSight Mini optical tactile sensors."""
    root = cache_root()
    if arm in ("franka", "fr3"):
        p = root / "models" / "robot-composites" / "fr3-robotiq-gelsight-v1.usdc"
        if not p.is_file():
            from sensetwin.robots.tactile_grippers import ensure_franka_gelsight_usd
            return ensure_franka_gelsight_usd()
        return str(p)
    if arm == "aloha":
        return aloha_robot_usd(gelsight=True)
    raise ValueError(f"GelSight composite not yet built for arm {arm!r}")


def xense_robot_usd(arm: str = "franka") -> str:
    """Return USD path for FR3+Robotiq or ALOHA 2 + dual OpenViTac XenseWS optical tactile sensors."""
    root = cache_root()
    if arm in ("franka", "fr3"):
        p = root / "models" / "robot-composites" / "fr3-robotiq-xense-v1.usdc"
        if not p.is_file():
            from sensetwin.robots.tactile_grippers import ensure_franka_xense_usd
            return ensure_franka_xense_usd()
        return str(p)
    if arm == "aloha":
        return aloha_robot_usd(xense=True)
    raise ValueError(f"XenseWS composite not yet built for arm {arm!r}")


def aloha_robot_usd(*, gelsight: bool = False, xense: bool = False, tactile: str | None = None) -> str:
    """Return USD path for official ALOHA 2 (vx300s) arm (stock, dual GelSight Mini, or dual OpenViTac XenseWS)."""
    root = cache_root()
    tac = (tactile or ("xense" if xense else ("gelsight" if gelsight else "none"))).lower()
    if tac == "xense":
        p = root / "models" / "robot-composites" / "aloha-vx300s-xense-v1.usdc"
        if not p.is_file():
            from sensetwin.robots.tactile_grippers import ensure_aloha_xense_usd
            return ensure_aloha_xense_usd()
        return str(p)
    if tac == "gelsight":
        p = root / "models" / "robot-composites" / "aloha-vx300s-gelsight-v1.usdc"
        if not p.is_file():
            from sensetwin.robots.tactile_grippers import ensure_aloha_gelsight_usd
            return ensure_aloha_gelsight_usd()
        return str(p)
    p = root / "models" / "robot-composites" / "aloha-vx300s-v7.usdc"
    if not p.is_file():
        from sensetwin.robots.aloha_usd import ensure_aloha_vx300s_usd
        return ensure_aloha_vx300s_usd()
    return str(p)
