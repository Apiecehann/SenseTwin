"""Restore or check the optional T01 numerical environment on a Linux x86-64 host.

The private runtime snapshot is installed separately from the task bundle. No
episode, pickup file, camera image, or prior task outcome is part of the snapshot.
"""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensetwin.envs.sim2real_bench.multimodal.chip_runtime import LOCK, WINE, digest, fingerprint

ARCHIVE_SHA256 = "0a362200d6423328a309b524569d85ca2febfbe6317a96b258ecfc3fe0f92e16"


def verify(root):
    target = json.loads(LOCK.read_text(encoding="utf8"))["runtime"]
    if fingerprint(root) != target:
        raise ValueError("Unverified T01 numerical runtime")
    return target


def restore(archive, root):
    if root.exists():
        raise FileExistsError("Choose a new T01 runtime directory")
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected T01 runtime archive")
    root.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for entry in bundle:
            if not (entry.isfile() or entry.isdir()):
                raise ValueError("Unexpected link in T01 runtime archive")
            bundle.extract(entry, root, filter="data")
    verify(root)
    # Wine owns the installation-specific registry and local drive map.
    libs = root / "wine/usr/lib"
    env = dict(
        HOME=str(root),
        PATH=f"{libs}/wine:/usr/bin:/bin",
        LD_LIBRARY_PATH=str(libs / "x86_64-linux-gnu"),
        WINEPREFIX=str(root / "bottle"),
        WINEARCH="win64",
        WINEDLLOVERRIDES="mscoree,mshtml=;ucrtbase=n,b",
        WINEDEBUG="-all",
        LANG="C.UTF-8",
    )
    boot = subprocess.run(
        [str(root / WINE), "wineboot", "-u"],
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    (root / "wineboot.log").write_bytes(boot.stdout)
    boot.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Existing runtime to check, or a fresh location with --restore"
    )
    parser.add_argument("--restore", type=Path, help="Pinned T01 runtime tar.gz on the host")
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("Use an x86-64 Linux host")
    root = args.root.resolve()
    if args.restore:
        restore(args.restore.resolve(strict=True), root)
    state = verify(root)
    if (root / "bottle/dosdevices/z:").resolve(strict=True) != Path("/"):
        raise ValueError("Unexpected Wine drive mapping")
    print(json.dumps(dict(root=str(root), **state)))


if __name__ == "__main__":
    main()
