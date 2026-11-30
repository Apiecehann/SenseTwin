"""Compare recorded trajectories with matched seeds (docs/07-visualization §15)."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visualization.gallery import write_gallery


def compare_galleries(policy, reference, out, view="closeup"):
    policy, reference, out = Path(policy), Path(reference), Path(out)
    indexes = [json.loads((folder / "gallery.json").read_text()) for folder in (policy, reference)]
    manifests = [json.loads((folder / "presentation.json").read_text()) for folder in (policy, reference)]
    if manifests[0]["source_spec_hash"] != manifests[1]["source_spec_hash"]:
        raise ValueError("comparison requires the same source task/sensor specification")
    if manifests[0]["fps"] != manifests[1]["fps"]:
        raise ValueError("comparison requires the same simulation frame rate")
    seeds = [entry["seed"] for entry in indexes[1]["trials"]]
    if None in seeds or len(seeds) != len(set(seeds)):
        raise ValueError("reference seeds must be present and unique")
    by_seed = {entry["seed"]: entry for entry in indexes[1]["trials"]}
    entries = []
    labels = {"success": "成功", "failed": "未在时限内完成", "error": "提前终止"}
    for original in indexes[0]["trials"]:
        if original["seed"] not in by_seed:
            raise ValueError(f"missing reference seed {original['seed']}")
        expert = by_seed[original["seed"]]
        entry = copy.deepcopy(original)
        entry.update(files={}, posters={}, bytes={}, view_labels={})
        pair = [("policy", original, policy, "原策略"), ("expert", expert, reference, "脚本专家")]
        # The longest trajectory drives the shared clock. A shorter one holds its final frame.
        pair.sort(key=lambda row: -row[1]["steps"])
        for key, trial, folder, label in pair:
            source = folder / trial["files"][view]
            if not source.is_file():
                raise ValueError(f"missing video: {source}")
            entry["files"][key] = Path(os.path.relpath(source, out)).as_posix()
            if view in trial.get("posters", {}):
                entry["posters"][key] = Path(os.path.relpath(folder / trial["posters"][view], out)).as_posix()
            entry["bytes"][key] = trial["bytes"].get(view, source.stat().st_size)
            seconds = trial["steps"] / manifests[0]["fps"]
            entry["view_labels"][key] = f"{label} · {labels[trial['outcome']]} · {seconds:.2f} s"
        entry["fps"] = manifests[0]["fps"]
        entries.append(entry)
    out.mkdir(parents=True, exist_ok=True)
    return write_gallery(out, entries, title="RGB 策略与脚本专家 · 相同种子对照",
                         note="按仿真时间同步，默认 1×。较短轨迹结束后停在结果帧。筛选和汇总对应原策略；每个视角分别标注自己的结果。展示图像为高清位姿回放，原策略输入与评测结果保持不变。",
                         source=str(policy))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--policy", required=True, help="policy presentation directory")
    parser.add_argument("--reference", required=True, help="reference presentation directory")
    parser.add_argument("--out", required=True, help="comparison page directory")
    parser.add_argument("--view", default="closeup", help="named view shared by both galleries")
    args = parser.parse_args(argv)
    try:
        compare_galleries(args.policy, args.reference, args.out, args.view)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
