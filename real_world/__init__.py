"""Physical robot Sim-to-Real alignment, hardware drivers, teleop collection, and 30 Hz deployment suite.

Heavy runtime dependencies (`torch` in `deploy.py`, `h5py` in `teleop_collector.py`) are loaded
lazily via `__getattr__` so zero-motion `--doctor` preflight and hardware drivers stay lightweight.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from real_world.aligner import SenseTwinObservationAligner, normalize_handeye_transform
from real_world.config import (
    FrankaArmConfig,
    OpticalTactileConfig,
    RealHardwareConfig,
    RealSenseViewConfig,
    RobotiqSerialConfig,
    SafetyConfig,
    TeleopConfig,
    hardware_config_from_dict,
    load_hardware_config,
)
from real_world.doctor import DoctorCheck, format_doctor_report, run_hardware_doctor
from real_world.interfaces import (
    RealCartesianArm,
    RealRGBDCamera,
    RealRobotArm,
    RealTactileSensor,
    RealTeleopDevice,
)
from real_world.robots import (
    BimanualAloha2RealArm,
    BimanualPiperNeoteRealArm,
    EMBODIMENT_SPECS,
    EmbodimentSpec,
    FlexivRizonRealArm,
    FrankaRealArm,
    make_dry_run_arm,
)
from real_world.safety import SafetyStopError, SourceFreshnessTracker
from real_world.specs import CameraCalibration, RealActionCommand, RealObservationFrame
from sensetwin.sensors.tactile.tactile_frame import TactileFrame

if TYPE_CHECKING:
    from real_world.deploy import RealWorldPolicyRunner
    from real_world.station import RealHardwareStation
    from real_world.teleop_collector import (
        RealEpisodeBuffer,
        RealTeleopCollector,
        append_episode_to_hdf5,
    )

__all__ = [
    "BimanualAloha2RealArm",
    "BimanualPiperNeoteRealArm",
    "CameraCalibration",
    "DoctorCheck",
    "EMBODIMENT_SPECS",
    "EmbodimentSpec",
    "FlexivRizonRealArm",
    "FrankaArmConfig",
    "FrankaRealArm",
    "OpticalTactileConfig",
    "RealActionCommand",
    "RealCartesianArm",
    "RealEpisodeBuffer",
    "RealHardwareConfig",
    "RealHardwareStation",
    "RealObservationFrame",
    "RealRGBDCamera",
    "RealRobotArm",
    "RealSenseViewConfig",
    "RealTactileSensor",
    "RealTeleopCollector",
    "RealTeleopDevice",
    "RealWorldPolicyRunner",
    "RobotiqSerialConfig",
    "SafetyConfig",
    "SafetyStopError",
    "SenseTwinObservationAligner",
    "SourceFreshnessTracker",
    "TactileFrame",
    "TeleopConfig",
    "append_episode_to_hdf5",
    "format_doctor_report",
    "hardware_config_from_dict",
    "load_hardware_config",
    "make_dry_run_arm",
    "normalize_handeye_transform",
    "run_hardware_doctor",
]


def __getattr__(name: str) -> Any:
    if name == "RealWorldPolicyRunner":
        from real_world.deploy import RealWorldPolicyRunner

        return RealWorldPolicyRunner
    if name == "RealHardwareStation":
        from real_world.station import RealHardwareStation

        return RealHardwareStation
    if name in ("RealEpisodeBuffer", "RealTeleopCollector", "append_episode_to_hdf5"):
        from real_world import teleop_collector

        return getattr(teleop_collector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
