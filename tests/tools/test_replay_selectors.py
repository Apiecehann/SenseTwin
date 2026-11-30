"""Registered task and config-file selection for trajectory rendering."""

import pytest

pytest.importorskip("rerun")

from tools.replay_render import parse_args


def test_registered_task_selector_needs_no_yaml():
    args = parse_args(["--recording", "unused", "--task", "OSL-AudioTap-Warp-v0"])
    assert args.task == "OSL-AudioTap-Warp-v0"
    assert args.task_config is None


def test_replay_rejects_two_task_selectors():
    with pytest.raises(SystemExit):
        parse_args(["--recording", "unused", "--task", "OSL-AudioTap-Warp-v0",
                    "--task-config", "unused.yml"])
