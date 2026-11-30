"""Interpret completed run evidence; missing evidence never passes."""

import json
from pathlib import Path


def completed_successes(summary):
    evaluation = summary.get("evaluation", summary)
    successes = int(evaluation.get("successes", 0))
    episodes = int(evaluation.get("episodes", 0))
    return successes, episodes


def latest_status(root):
    summaries = sorted(Path(root).glob("*/*/summary.json"))
    configs = sorted(Path(root).glob("*/*/config.json"))
    candidates = {p.parent for p in (*summaries, *configs)}
    if not candidates:
        return "not_run", 0, 0
    latest = max(candidates, key=lambda p: p.name)
    summary = latest / "summary.json"
    if not summary.exists():
        return "unfinished", 0, 0
    successes, episodes = completed_successes(
        json.loads(summary.read_text(encoding="utf-8"))
    )
    if episodes == 0:
        return "unfinished", successes, episodes
    return (
        ("passed" if successes == episodes else "physical_failure"),
        successes,
        episodes,
    )
