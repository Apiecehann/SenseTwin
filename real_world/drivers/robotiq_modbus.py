"""USB-RS485 Modbus-RTU driver for Robotiq 2F-85 / Hand-E grippers with watchdog-safe recovery."""
from __future__ import annotations

from dataclasses import dataclass
import glob
import os
from pathlib import Path
import time
from typing import Any


class ModbusExceptionError(RuntimeError):
    """Raised when the slave device returns a valid 5-byte Modbus-RTU exception frame."""

    def __init__(self, function_code: int, exception_code: int, raw: bytes) -> None:
        super().__init__(
            f"Modbus exception response (func={function_code:#04x}, code={exception_code:#04x}, raw={raw.hex()})"
        )
        self.function_code = function_code
        self.exception_code = exception_code
        self.raw = raw


@dataclass(frozen=True, slots=True)
class RobotiqState:
    """Decoded 6-byte Robotiq input register block (`0x07D0..0x07D2`)."""

    position: int
    requested_position: int
    current: int
    status: int
    fault_status: int = 0
    raw: bytes = b""

    @property
    def open_fraction(self) -> float:
        """Normalized opening in `[0.0, 1.0]` (`1.0` = full open `pos=0`, `0.0` = closed `pos=255`)."""
        return max(0.0, min(1.0, 1.0 - (self.position / 255.0)))

    def width_m(self, max_width_m: float = 0.085) -> float:
        return float(max_width_m) * self.open_fraction

    @property
    def gact(self) -> int:
        return self.status & 0x01

    @property
    def ggto(self) -> int:
        return (self.status >> 3) & 0x01

    @property
    def gsta(self) -> int:
        return (self.status >> 4) & 0x03

    @property
    def gobj(self) -> int:
        return (self.status >> 6) & 0x03

    @property
    def is_ready(self) -> bool:
        return self.gact == 1 and self.gsta == 3 and self.fault_status == 0


def crc16_modbus(payload: bytes) -> int:
    """Compute standard little-endian Modbus-RTU CRC-16 (poly `0xA001`, init `0xFFFF`)."""
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def append_crc(payload: bytes) -> bytes:
    crc = crc16_modbus(payload)
    return payload + bytes((crc & 0xFF, (crc >> 8) & 0xFF))


def _verify_crc(frame: bytes) -> None:
    expected_crc = crc16_modbus(frame[:-2])
    got_crc = frame[-2] | (frame[-1] << 8)
    if expected_crc != got_crc:
        raise ValueError(f"Modbus CRC mismatch: expected {expected_crc:#06x}, got {got_crc:#06x}")


def serial_port_owners(port: str) -> list[str]:
    """Inspect `/proc/[pid]/fd` on Linux to report any process currently holding `port`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    try:
        target = str(Path(port).resolve())
    except OSError:
        target = str(port)
    my_pid = os.getpid()
    owners: list[str] = []
    for fd_dir in proc_root.glob("[0-9]*/fd"):
        pid_text = fd_dir.parent.name
        if not pid_text.isdigit() or int(pid_text) == my_pid:
            continue
        try:
            links = list(fd_dir.iterdir())
        except OSError:
            continue
        for link in links:
            try:
                dest = os.readlink(link)
            except OSError:
                continue
            if dest == target or dest == port:
                cmdline_path = fd_dir.parent / "cmdline"
                try:
                    cmd = cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
                except OSError:
                    cmd = "unknown"
                owners.append(f"pid={pid_text} ({cmd[:80]})")
                break
    return owners


def resolve_robotiq_port(port: str = "auto") -> str:
    """Resolve `'auto'` to `/dev/serial/by-id/*` or `/dev/ttyUSB*`."""
    if port and port != "auto":
        return port
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    for cand in by_id:
        low = cand.lower()
        if any(tag in low for tag in ("ftdi", "usb-serial", "rs485", "robotiq", "ch34")):
            return cand
    usb = sorted(glob.glob("/dev/ttyUSB*"))
    if usb:
        return usb[0]
    return "/dev/ttyUSB0"


def _clip_byte(val: int) -> int:
    return max(0, min(255, int(round(val))))


class RobotiqModbusGripper:
    """Direct Modbus-RTU controller for Robotiq 2F-85 / Hand-E grippers."""

    def __init__(
        self,
        port: str = "auto",
        *,
        baudrate: int = 115200,
        slave_id: int = 9,
        timeout_s: float = 0.2,
        max_width_m: float = 0.085,
        serial_handle: Any = None,
    ) -> None:
        self.port = resolve_robotiq_port(port)
        self.baudrate = int(baudrate)
        self.slave_id = int(slave_id)
        self.timeout_s = float(timeout_s)
        self.max_width_m = float(max_width_m)
        self._serial = serial_handle
        self._last_state: RobotiqState | None = None
        self.request_attempts = 3

    @property
    def last_state(self) -> RobotiqState | None:
        return self._last_state

    def connect(self, *, activate: bool = False) -> None:
        opened_here = False
        if self._serial is None:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("pyserial is required for Robotiq USB-RS485 control") from exc
            owners = serial_port_owners(self.port)
            if owners:
                raise RuntimeError(
                    f"Robotiq serial port {self.port} is already held by {owners}; "
                    "use gripper_backend='deoxys_zmq' if robotiq_gripper_bridge_serial is active"
                )
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=8,
                parity=serial.PARITY_NONE,
                stopbits=1,
                timeout=self.timeout_s,
                write_timeout=self.timeout_s,
                exclusive=True,
            )
            opened_here = True
        try:
            if activate:
                self.activate()
            else:
                state = self.recover_readonly_if_needed()
                if not state.is_ready:
                    raise RuntimeError(
                        f"Robotiq gripper on {self.port} is not ready "
                        f"(gact={state.gact}, gsta={state.gsta}, fault={state.fault_status:#04x}); "
                        "set activate_on_connect=True to run full activation"
                    )
        except Exception:
            if opened_here:
                self.close()
            raise

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None

    def recover_readonly_if_needed(self) -> RobotiqState:
        """Poll state without ever issuing a reset `[0x0000]` that could move fingers.

        After an idle link, the first response often reports communication watchdog `0x09`
        while `gact == 1`. Resuming reads clears `0x09` cleanly without finger motion.
        """
        state = self.read_state()
        if state.is_ready:
            return state
        if state.gact == 1 and state.fault_status == 0x09:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                time.sleep(0.05)
                state = self.read_state()
                if state.is_ready:
                    return state
                if state.fault_status not in (0, 0x09):
                    break
        return state

    def activate(self) -> None:
        """Activate an unactivated gripper, refusing destructive resets on transient read failures."""
        state = self.recover_readonly_if_needed()
        if state.is_ready:
            return
        if state.gact == 1 and state.fault_status == 0x09:
            raise TimeoutError(
                "Robotiq watchdog 0x09 did not clear on read resume; refusing destructive reset"
            )
        if state.gact == 1 and state.fault_status == 0:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                state = self.read_state()
                if state.is_ready:
                    return
                time.sleep(0.05)
            if state.gsta != 3:
                raise TimeoutError(f"Robotiq activation stalled with gsta={state.gsta}")

        # Only issue reset + activate when we hold a verified inactive or faulted status response.
        self._write_registers(0x03E8, [0x0000, 0x0000, 0x0000])
        time.sleep(0.05)
        self._write_registers(0x03E8, [0x0100, 0x0000, 0x0000])
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            state = self.read_state()
            if state.is_ready:
                return
            time.sleep(0.05)
        raise TimeoutError(
            f"Timed out activating Robotiq gripper (gact={state.gact}, gsta={state.gsta}, fault={state.fault_status:#04x})"
        )

    def read_state(self) -> RobotiqState:
        """Read 3 input/holding registers starting at `0x07D0`."""
        req = append_crc(bytes((self.slave_id, 0x04, 0x07, 0xD0, 0x00, 0x03)))
        resp = self._transact(req, expected_len=11, expected_prefix=bytes((self.slave_id, 0x04, 0x06)))
        data = resp[3:9]
        state = RobotiqState(
            status=data[0],
            fault_status=data[2],
            requested_position=data[3],
            position=data[4],
            current=data[5],
            raw=bytes(data),
        )
        self._last_state = state
        return state

    def move_open_fraction(self, open_fraction: float, *, speed: int = 200, force: int = 20) -> None:
        """Command normalized opening in `[0.0, 1.0]` (`1.0` = full open `pos=0`)."""
        frac = max(0.0, min(1.0, float(open_fraction)))
        pos = _clip_byte(int(round((1.0 - frac) * 255.0)))
        self.move_raw(pos, speed=speed, force=force)

    def move_width_m(self, width_m: float, *, speed: int = 200, force: int = 20) -> None:
        if self.max_width_m <= 0.0:
            raise ValueError("max_width_m must be positive")
        frac = max(0.0, min(1.0, float(width_m) / self.max_width_m))
        self.move_open_fraction(frac, speed=speed, force=force)

    def move_raw(self, position: int, *, speed: int = 200, force: int = 20) -> None:
        p = _clip_byte(position)
        s = _clip_byte(speed)
        f = _clip_byte(force)
        # Register 0x03E8: rACT=1, rGTO=1 -> 0x0900; Reg 0x03E9: 0x00 | pos; Reg 0x03EA: speed<<8 | force
        words = [0x0900, p & 0xFF, ((s & 0xFF) << 8) | (f & 0xFF)]
        self._write_registers(0x03E8, words)

    def stop(self) -> None:
        """Keep `rACT=1` and clear `rGTO=0` without resetting or releasing."""
        pos = self._last_state.requested_position if self._last_state is not None else 0
        self._write_registers(0x03E8, [0x0100, pos & 0xFF, 0x0000])

    def _write_registers(self, start_addr: int, words: list[int]) -> None:
        count = len(words)
        byte_count = count * 2
        header = bytes(
            (
                self.slave_id,
                0x10,
                (start_addr >> 8) & 0xFF,
                start_addr & 0xFF,
                (count >> 8) & 0xFF,
                count & 0xFF,
                byte_count,
            )
        )
        body = b"".join(bytes(((w >> 8) & 0xFF, w & 0xFF)) for w in words)
        self._transact(
            append_crc(header + body),
            expected_len=8,
            expected_prefix=header[:6],
        )

    def _transact(
        self,
        request: bytes,
        *,
        expected_len: int,
        expected_prefix: bytes | None = None,
    ) -> bytes:
        if self._serial is None:
            raise RuntimeError("Robotiq serial port is not connected")
        last_err: Exception | None = None
        for _ in range(max(1, int(self.request_attempts))):
            try:
                reset_in = getattr(self._serial, "reset_input_buffer", None)
                if callable(reset_in):
                    reset_in()
                self._serial.write(request)
                flush = getattr(self._serial, "flush", None)
                if callable(flush):
                    flush()

                # Read 2-byte header first so 5-byte Modbus exception frames are parsed cleanly
                # instead of timing out while waiting for `expected_len` bytes.
                head = bytes(self._serial.read(2))
                if len(head) < 2:
                    raise TimeoutError(f"Incomplete Modbus header ({len(head)}/2 bytes)")
                if head[0] == self.slave_id and (head[1] & 0x80):
                    tail = bytes(self._serial.read(3))
                    if len(tail) < 3:
                        raise TimeoutError(f"Incomplete Modbus exception frame ({2 + len(tail)}/5 bytes)")
                    exc_frame = head + tail
                    _verify_crc(exc_frame)
                    raise ModbusExceptionError(head[1] & 0x7F, exc_frame[2], exc_frame)

                rest = bytes(self._serial.read(expected_len - 2))
                resp = head + rest
                if len(resp) != expected_len:
                    raise TimeoutError(f"Incomplete Modbus reply ({len(resp)}/{expected_len} bytes)")
                _verify_crc(resp)
                if resp[0] != self.slave_id or resp[1] != request[1]:
                    raise ValueError(
                        f"Unexpected Modbus reply header {resp[:2].hex()} for request {request[:2].hex()}"
                    )
                if expected_prefix is not None and not resp.startswith(expected_prefix):
                    raise ValueError(
                        f"Modbus reply echo mismatch: expected prefix {expected_prefix.hex()}, got {resp[:len(expected_prefix)].hex()}"
                    )
                return resp
            except ModbusExceptionError:
                raise
            except Exception as exc:
                last_err = exc
                time.sleep(0.01)
        assert last_err is not None
        raise last_err
