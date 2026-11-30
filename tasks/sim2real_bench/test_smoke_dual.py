"""Quick 3-second smoke test for Franka+Robotiq and Bimanual ALOHA ViperX 300S in harness."""
from __future__ import annotations

import sys
import torch

from deps import RigidBodyPropertiesCfg, RigidObjectCfg, UsdFileCfg
from tasks.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta, run_benchmark_task
from tasks.sim2real_bench.servos import aloha_top_down, top_down_franka
from tasks.sim2real_bench.usd_kit import UsdBuilder


def _make_block_usd() -> str:
    b = UsdBuilder("SmokeBlock", mass_kg=0.06)
    m = b.material("red", (0.85, 0.18, 0.16), roughness=0.35)
    b.add_box((0, 0, 0), (0.036, 0.036, 0.036), mat=m, color=(0.85, 0.18, 0.16))
    return b.export("smoke_block")


def smoke_franka():
    usd = _make_block_usd()

    def entities():
        return {
            "block": RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/SmokeBlock",
                spawn=UsdFileCfg(usd_path=usd, rigid_props=RigidBodyPropertiesCfg()),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, -0.06, 0.019)),
            )
        }

    class Ctrl:
        def step(self, ctx):
            t = ctx.time_s
            rot = top_down_franka(0.0, device=ctx.device)
            if t < 0.9:
                pos = torch.tensor([0.45, -0.06, 0.14], device=ctx.device)
                w = 0.042
            elif t < 1.8:
                pos = torch.tensor([0.45, -0.06, 0.020], device=ctx.device)
                w = 0.042
            elif t < 2.4:
                pos = torch.tensor([0.45, -0.06, 0.020], device=ctx.device)
                w = 0.012
            else:
                pos = torch.tensor([0.45, 0.06, 0.16], device=ctx.device)
                w = 0.012
            ctx.servo.command(pos, rot, w)

    def check(ctx):
        p = ctx.scene["block"].data.root_link_pose_w.torch[0, :3].detach().cpu().tolist()
        return p[2] > 0.08, {"final_pos": p}

    return BenchTaskDef(
        task_id="_smoke_franka",
        modality="smoke",
        robot_mode="franka_robotiq",
        title_en="Smoke Franka Robotiq",
        title_zh="冒烟 Franka",
        duration_s=3.8,
        build_entities=entities,
        controller_factory=lambda ctx: Ctrl(),
        check_success=check,
        audio_meta=TaskAudioMeta(material="wood_medium_2", mechanism="impact", prompt="wooden block picked up on table"),
        contact_pairs=[("block_table", ("SmokeBlock",), ("Table",))],
    )


def smoke_aloha():
    usd = _make_block_usd()

    def entities():
        return {
            "block": RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/SmokeBlock",
                spawn=UsdFileCfg(usd_path=usd, rigid_props=RigidBodyPropertiesCfg()),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.46, 0.0, 0.019)),
            )
        }

    class Ctrl:
        def step(self, ctx):
            t = ctx.time_s
            rl = aloha_top_down("left", 0.0, device=ctx.device)
            rr = aloha_top_down("right", 0.0, device=ctx.device)
            pl = torch.tensor([0.48, 0.14 if t < 1.2 else 0.06, 0.15 if t < 1.2 else 0.09], device=ctx.device)
            pr = torch.tensor([0.48, -0.14 if t < 1.2 else -0.06, 0.15 if t < 1.2 else 0.09], device=ctx.device)
            ctx.servo.left.command(pl, rl, 0.036 if t < 2.0 else 0.012)
            ctx.servo.right.command(pr, rr, 0.036 if t < 2.0 else 0.012)

    def check(ctx):
        lp = ctx.servo.left.tool_pos()[0].detach().cpu().tolist()
        rp = ctx.servo.right.tool_pos()[0].detach().cpu().tolist()
        return (abs(lp[1] - 0.06) < 0.04 and abs(rp[1] + 0.06) < 0.04 and abs(lp[2] - 0.09) < 0.04), {"left_tool": lp, "right_tool": rp}

    return BenchTaskDef(
        task_id="_smoke_aloha",
        modality="smoke",
        robot_mode="aloha_bimanual",
        title_en="Smoke ALOHA Bimanual",
        title_zh="冒烟 ALOHA 双臂",
        duration_s=3.0,
        build_entities=entities,
        controller_factory=lambda ctx: Ctrl(),
        check_success=check,
        audio_meta=TaskAudioMeta(material="wood_medium_2", mechanism="impact", prompt="dual arm manipulation on table"),
        contact_pairs=[("block_table", ("SmokeBlock",), ("Table",))],
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "franka"
    task = smoke_franka() if mode == "franka" else smoke_aloha()
    res = run_benchmark_task(task)
    print("RESULT:", res)
