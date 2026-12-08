"""Console and summary records for scripted Bench collection."""

from __future__ import annotations

from typing import Any


def attempt_summary(
    env: Any,
    result: dict[str, Any],
    *,
    attempts: int,
    collected: int | None,
    variant_id: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "attempt": attempts,
        "saved_idx": collected if (result["success"] and collected is not None) else None,
        "variant_id": variant_id,
        "seed": seed,
        "success": bool(result["success"]),
        "elapsed_s": result["elapsed_s"],
        "metrics": result["metrics"],
        "spec": env.context(0).ep_spec.to_meta_dict(),
    }


def print_attempt(
    task: Any,
    result: dict[str, Any],
    *,
    variant_id: int,
    seed: int,
    collected: int,
    need: int,
) -> None:
    print(
        f"[{task.task_id}] v{variant_id} seed={seed} "
        f"{'PASS' if result['success'] else 'FAIL'} "
        f"({collected + int(result['success'])}/{need}) "
        f"dt={result['elapsed_s']}s metrics={result['metrics']}",
        flush=True,
    )
