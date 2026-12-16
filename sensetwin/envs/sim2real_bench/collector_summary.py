"""Human- and automation-facing summaries for Bench collection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_summary(
    task: Any,
    out_dir: Path,
    h5_path: Path,
    target: int,
    saved: int,
    attempts: int,
    headless: bool,
    episodes: list[dict[str, Any]],
    elapsed: float,
    contract: dict | None = None,
) -> dict[str, Any]:
    """Writes and returns the established collection summary."""
    pass_rate = saved / max(1, attempts)
    summary = _summary_values(
        task,
        h5_path,
        target,
        saved,
        attempts,
        headless,
        pass_rate,
    )
    if contract is not None:
        summary["sim2real_contract"] = contract
    if contract and contract.get("collection_split"):
        from .collection_v2 import summarize
        summary["collection_v2"] = summarize(episodes)
    summary["elapsed_s"] = round(elapsed, 2)
    summary["episodes"] = episodes
    path = out_dir / "collection_summary.json"
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _print_result(task, target, saved, attempts, pass_rate, summary)
    return summary


def _summary_values(
    task: Any,
    h5_path: Path,
    target: int,
    saved: int,
    attempts: int,
    headless: bool,
    pass_rate: float,
) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "mode": _mode(headless),
        "target_episodes": int(target),
        "saved_episodes": _saved_count(saved, headless),
        "passed_episodes": int(saved),
        "total_attempts": int(attempts),
        "pass_rate": round(pass_rate, 4),
        "num_variants": int(getattr(task, "num_variants", 1)),
        "h5_path": _h5_path(h5_path, headless),
    }


def _print_result(
    task: Any,
    target: int,
    saved: int,
    attempts: int,
    pass_rate: float,
    summary: dict[str, Any],
) -> None:
    print(
        f"[{task.task_id}] COLLECTION_DONE saved={saved}/{target} "
        f"attempts={attempts} pass_rate={pass_rate * 100:.1f}% "
        f"elapsed={summary['elapsed_s']}s",
        flush=True,
    )


def _mode(headless: bool) -> str:
    return "headless_stress" if headless else "osl_hdf5_collect"


def _saved_count(saved: int, headless: bool) -> int:
    return 0 if headless else int(saved)


def _h5_path(path: Path, headless: bool) -> str | None:
    return None if headless else str(path)
