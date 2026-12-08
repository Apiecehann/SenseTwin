"""Lazy-imported physical hardware drivers for Franka FR3, Robotiq, RealSense, optical tactile, and SpaceMouse."""
from __future__ import annotations

from real_world.drivers.franka_deoxys import DeoxysFrankaArm, inject_deoxys_path
from real_world.drivers.realsense_rgbd import RGBDFrame, RealSenseRGBDCamera
from real_world.drivers.robotiq_modbus import (
    RobotiqModbusGripper,
    RobotiqState,
    crc16_modbus,
    resolve_robotiq_port,
    serial_port_owners,
)
from real_world.drivers.spacemouse import SpaceMouseTeleop, find_spacemouse_hid
from real_world.drivers.tactile_optical import OpticalTactileSensor, resolve_v4l_device
from real_world.drivers.time_buffer import TimeBuffer, TimedItem

__all__ = [
    "DeoxysFrankaArm",
    "OpticalTactileSensor",
    "RGBDFrame",
    "RealSenseRGBDCamera",
    "RobotiqModbusGripper",
    "RobotiqState",
    "SpaceMouseTeleop",
    "TimeBuffer",
    "TimedItem",
    "crc16_modbus",
    "find_spacemouse_hid",
    "inject_deoxys_path",
    "resolve_robotiq_port",
    "resolve_v4l_device",
    "serial_port_owners",
]
