"""Read-only Twin26 simulation release checks. No dependencies beyond Python 3.10+."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CODES = [f"{letter}{i:02d}" for letter, count in zip("DTAO", (8, 8, 5, 5))
         for i in range(1, count + 1)]
ROLES = ("video", "model", "script", "evidence")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def check(root, code=None, candidates=(), expected=None):
    manifest = root / "tasks.lock.json"
    fingerprint = digest(manifest)
    if expected is None:
        expected = (root / "SHA256SUMS").read_text(encoding="utf8").split()[0]
    if fingerprint != expected:
        raise ValueError("任务清单与固定版本不符")
    data = json.loads(manifest.read_text(encoding="utf8"))
    items = data["tasks"]
    if [t["code"] for t in items] != CODES or data["scope"] != "simulation-reference":
        raise ValueError("任务清单必须包含 8D、8T、5A、5O，且仅用于仿真复核")
    all_files = data["files"]
    tracked = set()
    for t in items:
        names = set(t["files"])
        required = {t[x] for x in ROLES} | {name for _, name in t["extra"]}
        required.update(t.get("components", {}).values())
        if "additional_evidence" in t:
            required.add(t["additional_evidence"])
        if t["version"] != data["release"] + "/" + t["code"] or not required <= names:
            raise ValueError("任务与文件不匹配 " + t["code"])
        tracked.update(names)
    if tracked != set(all_files):
        raise ValueError("文件目录与任务清单不一致")
    for name, record in data["delivery"].items():
        if name not in {"index.html", "tasks.csv", "verify.py"} or digest(root / name) != record:
            raise ValueError("交付文件变更 " + name)
    selected = next((x for x in items if x["code"] == code), None)
    if code and not selected:
        raise ValueError("未知任务 " + code)
    if candidates and not selected:
        raise ValueError("--match 需要 --task")
    paths = selected["files"] if selected else sorted(tracked)
    folder = (root / "files").resolve(strict=True)
    errors = []
    for name in paths:
        p = folder / name
        ref = all_files[name]
        if (not p.is_file() or not p.resolve().is_relative_to(folder)
                or p.stat().st_size != ref["bytes"] or digest(p) != ref["sha256"]):
            errors.append("丢失或版本不符 " + name)
    if not selected:
        present = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        for name in sorted(present - tracked):
            if "__pycache__" not in Path(name).parts:
                errors.append("未登记的文件 " + name)
    if selected:
        lookup = {role: selected[role] for role in ROLES}
        lookup.update(selected.get("components", {}))
        for role, filename in candidates:
            if role not in lookup:
                raise ValueError("可比对的文件类型 " + ", ".join(lookup))
            actual = Path(filename)
            if not actual.is_file() or digest(actual) != all_files[lookup[role]]["sha256"]:
                errors.append(f"{code} {role} 不能认作本版文件 {filename}")
    if errors:
        raise ValueError("\n".join(errors[:10]) + f"\n共 {len(errors)} 处差异")
    return data, selected, len(paths), fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE, help="包含 tasks.lock.json 的版本目录")
    parser.add_argument("--task", choices=CODES)
    parser.add_argument("--match", nargs=2, action="append", default=[], metavar=("ROLE", "FILE"),
                        help="比对一个外部文件，角色可用 model、script、video、evidence 或本任务组件名")
    args = parser.parse_args()
    root = args.bundle.resolve()
    try:
        expected = None
        # In the source tree the committed manifest is the independent reference.
        if HERE.name == "scripts":
            pinned = HERE.parent / "configs/twin26/releases" / (root.name + ".json")
            expected = hashlib.sha256(pinned.read_text(encoding="utf8").encode("utf8")).hexdigest()
        data, item, n, fingerprint = check(root, args.task, args.match, expected)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        print(f"校验失败　{e}", file=sys.stderr)
        return 1
    print(data["release"], f"{n} 个文件一致", fingerprint)
    if item:
        print(item["version"], item["name"], item["edition"])
        print(item["scope"], item["limit"])
        for role in (*ROLES, *item.get("components", {})):
            filename = item[role] if role in ROLES else item["components"][role]
            print(role, root / "files" / filename)
    else:
        print("26 项仿真参考资料通过完整性校验。此结果不代表原生采集、策略或真机验收。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
