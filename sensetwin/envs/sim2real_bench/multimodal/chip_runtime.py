"""Optional T01 producer for an x86-64 Linux host. No reference trajectory is supplied to the worker.

Run the locked Windows solver in Wine with the Haswell CPU model. The native
expert still has to pass its own bitwise assertions before it can branch.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

QEMU = "qemu/usr/bin/qemu-x86_64-static"
WINE = "wine/usr/lib/wine/wine64"
CPU = "Haswell-noTSX"
RUNTIME = "t01-windows-qemu-wine-v1"
LOCK = Path(__file__).resolve().parents[4] / "configs/twin26/t01_runtime.lock.json"
IDENTITY = dict(
    execution=RUNTIME,
    host="Linux",
    guest="Windows",
    cpu=CPU,
    math="avx2",
    python="3.12.7",
    numpy="1.26.4",
    scipy="1.13.1",
    mujoco="3.12.0",
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(directory):
    """Hash relative names and bytes, excluding the user-specific Wine registry and caches."""
    directory = Path(directory)
    tree = hashlib.sha256()
    names = []
    for name in ("python", "vendor", "wine/usr/lib/wine", "wine/usr/lib/x86_64-linux-gnu/wine"):
        root = directory / name
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Missing T01 runtime directory: {name}")
        for p in root.rglob("*"):
            if p.is_symlink():
                raise ValueError(f"Symlink in T01 runtime: {p}")
            if p.is_file():
                names.append(p.relative_to(directory).as_posix())
    names.extend([QEMU, "bottle/drive_c/windows/system32/zlib1.dll"])
    for name in sorted(names):
        tree.update(name.encode("utf8") + b"\0" + bytes.fromhex(digest(directory / name)))
    return dict(count=len(names), sha256=tree.hexdigest())


def wine_path(path):
    return "Z:" + Path(path).resolve().as_posix()


def check_evidence(raw, case):
    """Check the guest identity and bind the actual trajectory and task verdict to it."""
    raw = Path(raw)
    item = json.loads((raw / "runtime.json").read_text(encoding="utf8"))
    expected = dict(
        **IDENTITY,
        case=case,
        runtime_lock_sha256=digest(LOCK),
        chip_sha256=digest(raw / "chip.npz"),
        metrics_sha256=digest(raw / "metrics.json"),
    )
    if item != expected:
        raise ValueError("T01 runtime or trajectory identity changed")
    return item


def produce(directory, worker, case, cwd, output):
    if not sys.platform.startswith("linux") or not __debug__:
        raise RuntimeError("The isolated T01 producer requires a Linux host with assertions")
    root = Path(directory).resolve(strict=True)
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if fingerprint(root) != lock["runtime"] or (root / "bottle/dosdevices/z:").resolve(strict=True) != Path(
        "/"
    ):
        raise ValueError("Unexpected T01 runtime or drive mapping")
    libs = root / "wine/usr/lib"
    env = dict(
        HOME=str(root),
        PATH=f"{libs}/wine:/usr/bin:/bin",
        LD_LIBRARY_PATH=str(libs / "x86_64-linux-gnu"),
        WINEPREFIX=str(root / "bottle"),
        WINEARCH="win64",
        WINELOADERNOEXEC="1",
        WINEDLLOVERRIDES="mscoree,mshtml=;ucrtbase=n,b",
        WINEDEBUG="-all",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OPENBLAS_CORETYPE="Haswell",
        PXR_WORK_THREAD_LIMIT="1",
        LANG="C.UTF-8",
    )
    cmd = [
        str(root / QEMU),
        "-cpu",
        CPU,
        str(root / WINE),
        str(root / "python/python.exe"),
        "-B",
        "-u",
        "-X",
        "utf8",
        wine_path(__file__),
        wine_path(worker),
        str(case),
        wine_path(output),
    ]
    # Wine needs a pipe here. The shared filesystem does not expose a Windows console handle.
    with (
        (output / "expert.log").open("xb") as log,
        subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ) as proc,
    ):
        for line in proc.stdout:
            log.write(line)
            log.flush()
    if proc.returncode:
        raise RuntimeError(f"T01 worker exited with {proc.returncode}. See {output/'expert.log'}")
    guest = json.loads((output / "guest.json").read_text(encoding="utf8"))
    if guest != dict(**IDENTITY, case=case):
        raise ValueError("Unexpected T01 guest runtime")
    report = dict(
        **guest,
        runtime_lock_sha256=digest(LOCK),
        chip_sha256=digest(output / "chip.npz"),
        metrics_sha256=digest(output / "metrics.json"),
    )
    (output / "runtime.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    check_evidence(output, case)


def guest_main():
    import platform
    import ctypes
    import numpy
    import scipy
    import mkl
    import mujoco

    if not __debug__ or sys.platform != "win32" or not sys.flags.isolated:
        raise RuntimeError("T01 requires an isolated Windows interpreter with assertions")
    worker, case, output = sys.argv[1:]
    guest = dict(
        execution=RUNTIME,
        host="Linux",
        guest=platform.system(),
        cpu=CPU,
        math=mkl.cbwr_get_auto_branch(),
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        mujoco=mujoco.__version__,
    )
    if guest != IDENTITY:
        raise RuntimeError(f"Unexpected T01 solver: {guest}")
    print(guest, flush=True)
    sys.path.insert(0, str(Path.cwd()))
    sys.argv = [worker, "T01", case, output]
    runpy.run_path(worker, run_name="__main__")
    if not ctypes.windll.kernel32.GetModuleHandleW("mkl_avx2.2.dll"):
        raise RuntimeError("T01 AVX2 numerical library was not loaded")
    (Path(output) / "guest.json").write_text(json.dumps(dict(**guest, case=int(case))), encoding="utf8")


if __name__ == "__main__":
    guest_main()
