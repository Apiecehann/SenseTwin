"""Registration order and targeted reset for replicated welds."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch
import warp as wp

from sensetwin.sim.backends import newton_welds as welds


def test_batched_weld_callback(monkeypatch):
    manager = Mock()
    builder = Mock(
        body_label=[
            f"/World/envs/env_{i}/{name}"
            for i in range(2)
            for name in ("box", "lid", "strap")
        ],
        body_world=[0, 0, 0, 1, 1, 1],
        body_q=[wp.transform_identity()] * 6,
    )
    builder.custom_attributes = {
        "mujoco:equality_constraint_world": SimpleNamespace(
            frequency="eq", values=[0, 1, 0, 0, 1, 1]
        ),
        "labels": SimpleNamespace(frequency="eq", values=["a", "b"]),
    }
    key = "mujoco:equality_constraint_type"
    builder.add_custom_values.side_effect = [{key: i} for i in range(2, 6)]
    monkeypatch.setattr(welds, "current_builder", lambda: builder)
    monkeypatch.setattr(welds, "resolve_symbol", lambda name: [manager])
    bank = welds.WeldBank(
        [
            welds.Weld("seal", "box", "lid"),
            welds.Weld("catch", "box", "strap", enabled=False),
        ],
        2,
    ).bind()
    manager.register_callback.assert_called_once()
    manager.register_callback.call_args.args[0]()
    bank.handle.deregister.assert_called_once()
    rows = builder.add_custom_values.call_args_list
    world = "mujoco:equality_constraint_world"
    assert [row.kwargs[world] for row in rows] == [0, 0, 1, 1]
    assert bank.rows == {"seal": [1, 4], "catch": [2, 5]}
    assert builder.custom_attributes["labels"].values[3] == "b"
    flags = torch.tensor([False, False, True, False, False, True])
    model = manager.get_model.return_value
    model.mujoco = SimpleNamespace(
        equality_constraint_enabled=wp.from_torch(flags)
    )
    bank.reset([1])
    assert flags.tolist() == [False, False, True, False, True, False]
    assert manager.add_model_change.call_count == 2
