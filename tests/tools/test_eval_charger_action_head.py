"""Evaluation must forward selected inputs and refuse unrelated cached rollouts."""
import json
from types import SimpleNamespace

import pytest

from tools import eval_charger_action_head as evaluator


def test_checkpoint_and_transport_reach_child_and_bind_reused_results(tmp_path, monkeypatch):
    task = tmp_path / "task.yml"
    task.write_text("task: fixture\n")
    checkpoint = tmp_path / "selected.pt"
    checkpoint.write_bytes(b"selected model")
    args = SimpleNamespace(checkpoint=checkpoint, model_run=tmp_path / "model", tests=tmp_path / "tests",
                           image_transport="jpeg", ode_discrete_gripper=False, max_steps=3000, device="cpu")
    output = tmp_path / "evaluation"
    commands = []

    def checked(command, log):
        commands.append(command)
        run = output / "task" / "run"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps(dict(successes=1)))
        (run / "recording.rrd").write_bytes(b"recording")

    monkeypatch.setattr(evaluator, "checked", checked)
    first = evaluator.run_one(args, task, output, 3)
    command, = commands
    assert command[command.index("--checkpoint") + 1] == checkpoint
    assert command[command.index("--image-transport") + 1] == "jpeg"
    assert evaluator.run_one(args, task, output, 3) == first
    assert len(commands) == 1
    args.replan_steps = 4
    with pytest.raises(ValueError, match="fresh output"):
        evaluator.run_one(args, task, output, 3)
    args.replan_steps = None
    args.image_transport = "raw"
    with pytest.raises(ValueError, match="fresh output"):
        evaluator.run_one(args, task, output, 3)
    args.image_transport = "jpeg"
    checkpoint.write_bytes(b"changed model")
    with pytest.raises(ValueError, match="fresh output"):
        evaluator.run_one(args, task, output, 3)


def test_historical_output_without_identity_is_not_reused(tmp_path):
    task = tmp_path / "task.yml"
    task.write_text("task: fixture\n")
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"model")
    (tmp_path / "summary.json").write_text('{"successes": 0}')
    (tmp_path / "recording.rrd").write_bytes(b"recording")
    args = SimpleNamespace(checkpoint=checkpoint, model_run=tmp_path, image_transport="checkpoint",
                           ode_discrete_gripper=False, max_steps=3000)
    with pytest.raises(ValueError, match="unrecorded"):
        evaluator.run_one(args, task, tmp_path, 3)
