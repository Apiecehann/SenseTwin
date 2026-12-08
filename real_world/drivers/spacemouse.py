"""3Dconnexion SpaceMouse 6-DoF HID teleoperation driver (`RealTeleopDevice`).

Distills the Fudan Franka teleop hardening and fixes upstream Deoxys SpaceMouse conventions:
- Auto-discovers 3Dconnexion USB/wireless HID (`0x256F`) via `hidapi`
- Normalizes upstream Deoxys full-scale `dpos` (`0.005 * pos_sensitivity`) and incremental
  `rotation` (`R_curr @ R_prev.T`, seeded on first read so upstream's initial `diag(-1, 1, -1)`
  never commands a spurious `pi` rotation!) into `[-1, 1]^6` stick fractions
- Applies `translation_deadband` / `rotation_deadband` in normalized `[0, 1)` stick fraction units,
  then scales into physical meters (`max_pos_step_m * translation_scale`) and radians
  (`max_rot_step_rad * rotation_scale`)
- Repurposes right button as `'open'` (preventing Deoxys `_reset_state` from disabling motion)
  and pauses 6-DoF arm motion until `release_pause_s` elapses AND stick returns to neutral
"""
from __future__ import annotations

import time
from typing import Any
import numpy as np

from real_world.config import TeleopConfig
from real_world.drivers.franka_deoxys import inject_deoxys_path
from real_world.rotation import matrix_to_rotvec

_DEOXYS_DPOS_FULL_SCALE = 0.005
_DEOXYS_DROT_FULL_SCALE = 0.05


def find_spacemouse_hid(hid_module: Any = None) -> tuple[int, int, str]:
    """Locate a connected 3Dconnexion SpaceMouse `(vendor_id, product_id, name)` via `hidapi`."""
    if hid_module is None:
        try:
            import hid as hid_module
        except ImportError as exc:
            raise RuntimeError("hidapi (`import hid`) is required for SpaceMouse discovery") from exc
    for dev in hid_module.enumerate():
        vid = int(dev.get("vendor_id", 0))
        pid = int(dev.get("product_id", 0))
        product = str(dev.get("product_string") or dev.get("product") or "")
        manufacturer = str(dev.get("manufacturer_string") or "")
        if vid == 0x256F or "3Dconnexion" in manufacturer or "SpaceMouse" in product:
            return vid, pid, (product or manufacturer or "3Dconnexion SpaceMouse")
    raise RuntimeError("No 3Dconnexion SpaceMouse HID device found")


def _apply_deadband(vec: np.ndarray, deadband: float) -> np.ndarray:
    if deadband <= 0.0:
        return vec
    out = vec.copy()
    out[np.abs(out) < float(deadband)] = 0.0
    return out


class SpaceMouseTeleop:
    """6-DoF SpaceMouse teleoperation wrapper with open-release motion pause guard."""

    def __init__(
        self,
        config: TeleopConfig | None = None,
        *,
        deoxys_root: str | None = None,
        raw_device: Any = None,
    ) -> None:
        self.config = config or TeleopConfig()
        self._deoxys_root = deoxys_root
        self._device = raw_device
        self._last_left_pressed = False
        self._last_button_t = 0.0
        self._release_wait_neutral = False
        self._release_pause_until = 0.0
        self._tcp_ref_rot: np.ndarray | None = None
        self._prev_device_rot: np.ndarray | None = None

    @property
    def release_motion_paused(self) -> bool:
        return self._release_wait_neutral

    def start(self) -> None:
        if self._device is None:
            inject_deoxys_path(self._deoxys_root)
            try:
                from deoxys.utils.io_devices import SpaceMouse as DeoxysSpaceMouse
            except ImportError as exc:
                raise RuntimeError("deoxys.utils.io_devices.SpaceMouse is required to open SpaceMouse") from exc
            vid, pid, _ = find_spacemouse_hid()
            self._device = DeoxysSpaceMouse(vendor_id=vid, product_id=pid)
        start_ctrl = getattr(self._device, "start_control", None)
        if callable(start_ctrl):
            start_ctrl()
        self.reset_episode_state()

    def reset_episode_state(self) -> None:
        self._last_left_pressed = False
        self._release_wait_neutral = False
        self._release_pause_until = 0.0
        self._tcp_ref_rot = None
        self._prev_device_rot = None
        self._ensure_enabled()

    def close(self) -> None:
        if self._device is not None:
            close_fn = getattr(self._device, "close", None)
            if callable(close_fn):
                close_fn()
            self._device = None

    def read_teleop(
        self,
        *,
        ee_to_base: np.ndarray | None = None,
        now_mono_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str | None]:
        """Return `(delta_pos_3_m, delta_rotvec_3_rad, gripper_event)` in physical meters & radians."""
        now = time.monotonic() if now_mono_s is None else float(now_mono_s)
        if self._device is None:
            return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), None

        gripper_event = self._poll_buttons(now)
        self._ensure_enabled()
        state = self._device.get_controller_state()
        norm_pos, norm_rot = self._extract_normalized_axes(state)

        norm_pos = _apply_deadband(norm_pos, self.config.translation_deadband)
        norm_rot = _apply_deadband(norm_rot, self.config.rotation_deadband)
        is_neutral = bool(max(np.max(np.abs(norm_pos)), np.max(np.abs(norm_rot))) <= 1e-6)

        dpos = norm_pos * (float(self.config.max_pos_step_m) * float(self.config.translation_scale))
        drot = norm_rot * (float(self.config.max_rot_step_rad) * float(self.config.rotation_scale))

        if self.config.command_frame == "tcp_relative" and ee_to_base is not None:
            tcp_rot = np.asarray(ee_to_base, dtype=np.float64).reshape(4, 4)[:3, :3]
            if self._tcp_ref_rot is None:
                self._tcp_ref_rot = tcp_rot.copy()
            rel_rot = tcp_rot @ self._tcp_ref_rot.T
            dpos = rel_rot @ dpos
            drot = rel_rot @ drot
        elif self.config.command_frame not in ("tcp_relative", "base"):
            raise ValueError(
                f"teleop.command_frame must be 'tcp_relative' or 'base'; got {self.config.command_frame!r}"
            )

        if self._release_wait_neutral:
            dpos[:] = 0.0
            drot[:] = 0.0
            if now >= self._release_pause_until and is_neutral:
                self._release_wait_neutral = False

        return dpos.astype(np.float32), drot.astype(np.float32), gripper_event

    def _extract_normalized_axes(self, state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Extract normalized `[-1, 1]^3` translation & rotation stick deflections from Deoxys state."""
        pos_sens = max(1e-6, float(getattr(self._device, "pos_sensitivity", 1.0)))
        rot_sens = max(1e-6, float(getattr(self._device, "rot_sensitivity", 1.0)))

        if "norm_dpos" in state:
            norm_pos = np.clip(np.asarray(state["norm_dpos"], dtype=np.float64).reshape(3), -1.0, 1.0)
        else:
            raw_dpos = np.asarray(state.get("dpos", np.zeros(3)), dtype=np.float64).reshape(3)
            norm_pos = np.clip(raw_dpos / (_DEOXYS_DPOS_FULL_SCALE * pos_sens), -1.0, 1.0)

        if "norm_drot" in state:
            norm_rot = np.clip(np.asarray(state["norm_drot"], dtype=np.float64).reshape(3), -1.0, 1.0)
            return norm_pos, norm_rot

        has_raw_drot = "raw_drotation" in state
        raw_drot = np.asarray(state.get("raw_drotation", np.zeros(3)), dtype=np.float64).reshape(3)
        rot_mat: np.ndarray | None = None
        if "rotation" in state:
            cand = np.asarray(state["rotation"], dtype=np.float64)
            if cand.shape == (3, 3):
                rot_mat = cand

        inc_rotvec = np.zeros(3, dtype=np.float64)
        if rot_mat is not None:
            if self._prev_device_rot is None:
                self._prev_device_rot = rot_mat.copy()
            else:
                r_inc = rot_mat @ self._prev_device_rot.T
                self._prev_device_rot = rot_mat.copy()
                inc_rotvec = matrix_to_rotvec(r_inc).astype(np.float64)

        if has_raw_drot and (rot_mat is None or float(np.linalg.norm(inc_rotvec)) <= 1e-8):
            norm_rot = np.clip(raw_drot / (_DEOXYS_DROT_FULL_SCALE * rot_sens), -1.0, 1.0)
        else:
            norm_rot = np.clip(inc_rotvec / (_DEOXYS_DROT_FULL_SCALE * rot_sens), -1.0, 1.0)
        return norm_pos, norm_rot

    def _poll_buttons(self, now: float) -> str | None:
        right_pressed = bool(getattr(self._device, "_reset_state", 0))
        left_pressed = bool(getattr(self._device, "single_click_and_hold", False))
        cmd: str | None = None
        if right_pressed:
            self._ensure_enabled()
            self._last_left_pressed = left_pressed
            # Right button triggers release pause AND discards accumulated orientation reset jump
            self._prev_device_rot = None
            if now - self._last_button_t >= 0.12:
                self._last_button_t = now
                self._release_wait_neutral = True
                self._release_pause_until = now + float(self.config.release_pause_s)
                cmd = "open"
            return cmd

        want_close = left_pressed and (self.config.hold_to_close or not self._last_left_pressed)
        self._last_left_pressed = left_pressed
        if want_close and not self._release_wait_neutral and (now - self._last_button_t >= 0.12):
            self._last_button_t = now
            cmd = "close"
        return cmd

    def _ensure_enabled(self) -> None:
        if self._device is None:
            return
        if hasattr(self._device, "_reset_state"):
            self._device._reset_state = 0
        if hasattr(self._device, "_enabled"):
            self._device._enabled = True
