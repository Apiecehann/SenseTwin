"""Exercise registered 3D predicates against two-world physical traces."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R

from sensetwin.envs.sim2real_bench import d05_flower_vase as rose
from sensetwin.envs.sim2real_bench import score_3d_single as single
from sensetwin.envs.sim2real_bench.d07_fold_glasses import HINGES
from sensetwin.envs.sim2real_bench.score_3d import make_tracker
from sensetwin.envs.sim2real_bench.sim26_tasks_3d_single import (
    get_single_3d_tasks,
)
from sensetwin.envs.sim2real_bench.sim26_tasks_3d_bimanual import (
    get_bimanual_3d_tasks,
)


class Scene(dict):
    env_origins = torch.tensor([[0., 0., 0.], [2., 3., 1.]])


def rows(values):
    t = torch.as_tensor(values, dtype=torch.float64)
    return NS(torch=torch.stack([torch.zeros_like(t), t]))


def put(c, name, xyz, rot=R.identity()):
    p = np.asarray(xyz) + Scene.env_origins[1].numpy()
    point = rows(np.r_[p, rot.as_quat()])
    data = NS(root_link_pose_w=point, root_link_vel_w=rows([0.] * 6))
    c.scene[name] = NS(data=data)
    return data


@pytest.fixture(params=[True, False])
def episode(request):
    def start(index):
        tasks = get_single_3d_tasks() + get_bimanual_3d_tasks()
        task = tasks[index - 1]
        spec = task.sample_episode(np.random.default_rng(5), 0, 5)
        pairs = {k: 0. for k, *_ in task.contact_pairs}
        c = NS(
            task=task, env_id=1, scene=Scene(), scripted=request.param,
            ep_spec=spec, step_idx=0, phase="done",
            pair_forces=pairs, pair_monitors=pairs,
        )
        c.obs = make_tracker(c)
        return c
    return start


def tick(c, pairs=(), n=1):
    c.obs.pairs = set(pairs) | {(b, a) for a, b in pairs}
    for _ in range(n):
        c.step_idx += 1
        c.obs.after(c)


def pinch(label):
    return [("/Robot/" + side + "_pad/", label) for side in ("left", "right")]


def passed(c):
    return c.obs.result(c)[0]


def test_stack(episode):
    c = episode(1)
    put(c, "block_base", [0, 0, 0])
    put(c, "block_mid", [0, 0, .04])
    put(c, "block_top", [0, 0, .08])
    for label in ("BlockMid", "BlockTop"):
        tick(c, pinch("/" + label + "/"))
        assert not passed(c)
        tick(c)
    assert passed(c)
    put(c, "block_top", [0, 0, .089])
    tick(c, pinch("/BlockTop/"))
    put(c, "block_top", [0, 0, .08])
    tick(c)
    assert not passed(c)


def test_mug(episode):
    c = episode(2)
    put(c, "rack", [0, 0, 0])
    put(c, "mug", [-.06, -.05, .20962])
    tick(c, pinch(single.WALL), 4)
    hanging = [(single.MUG + "ear_", single.PEG)]
    tick(c, hanging, 29)
    assert not passed(c)
    tick(c, hanging)
    assert passed(c)
    tick(c, hanging + [(single.MUG, "/Robot/")])
    assert not passed(c)


def test_book(episode):
    c = episode(3)
    put(c, "bookshelf", [0, 0, 0])
    put(c, "target_book", [0, -.024, .016])
    tick(c, pinch(single.BOOK), 4)
    support = [(single.BOOK, single.SHELF + "bottom_col")]
    tick(c, support, 29)
    assert not passed(c)
    tick(c, support)
    assert passed(c)
    tick(c, support + [(single.BOOK, single.SHELF + "middle_col")])
    assert not passed(c)


def test_cabinet(episode):
    c = episode(4)
    art = put(c, "cabinet", [0, 0, 0])
    art.joint_pos = rows([1.5])
    c.scene["cabinet"].joint_names = ["SideHinge"]
    put(c, "block", [0, 0, .016])
    tick(c, pinch(single.DOOR + "grip_col"), 4)
    tick(c, pinch(single.BLOCK), 4)
    support = [(single.BLOCK, single.CASE + "floor_col")]
    tick(c, support, 29)
    assert not passed(c)
    tick(c, support)
    assert passed(c)
    tick(c, support + [(single.BLOCK, single.DOOR)])
    assert not passed(c)


def contacts(c, pairs, n):
    obs = c.obs
    count = len(pairs)
    obs.names = [item for pair in pairs for item in pair]
    obs.geom = torch.arange(2 * count, dtype=torch.int32).reshape(count, 2)
    obs.dist = torch.zeros(count)
    obs.world = torch.ones(count, dtype=torch.int32)
    obs.count = torch.tensor([count], dtype=torch.int32)
    obs.data = NS(nacon=obs.count, naconmax=100)
    for _ in range(n):
        obs.contact(c, 0.)


def test_contact_isolation(episode):
    c = episode(1)
    grip = pinch("/BlockTop/")
    contacts(c, grip, 1)
    assert c.obs.pinch("/BlockTop/")
    second = make_tracker(c)
    assert not second.pairs
    c.obs.before(c)
    c.env_id = 0
    c.obs.contact(c, 0.)
    assert not c.obs.pairs
    c.env_id = 1
    c.obs.dist[0] = .00021
    c.obs.contact(c, 0.)
    assert not c.obs.pinch("/BlockTop/")


def test_flower(episode):
    c = episode(5)
    arm = put(c, "robot", [0, 0, 0])
    arm.joint_pos = arm.default_joint_pos = rows([0.] * 7)
    c.servo = NS(arm_ids=list(range(7)))
    put(c, "vase", [0, 0, 0])
    put(c, "rose", rose.START, rose.rose_pose(np.pi / 2))
    flower = "/TamanRose/Collision/"
    rest = [(flower + k, "/Table") for k in ("Stem", "Bloom0")]
    tick(c, rest, 21)
    assert not passed(c)
    contacts(c, rest, 30)
    grip = pinch(flower + "Stem")
    contacts(c, grip, 10)
    tick(c, grip)
    put(c, "rose", [0, 0, .21])
    contacts(c, grip, 10)
    tick(c, grip)
    put(c, "rose", [0, 0, .072])
    contacts(c, grip, 10)
    tick(c, grip)
    tick(c, [(flower + "Stem", "/BisqueVase/Collision/Wall")], 45)
    assert not passed(c)
    contacts(c, [(flower + "Stem", "/BisqueVase/Collision/Wall")], 45)
    assert passed(c)


def test_markers(episode):
    c = episode(6)
    bank = c.task.weld_bank = Mock()
    for tag, x in zip(("red", "blue"), (.365, .478)):
        put(c, "body_" + tag, [x, .009, .100])
        put(c, "cap_" + tag, [x, .055, .100])
    tick(c, n=3)
    assert not passed(c)
    assert not bank.set_enabled.called
    tick(c)
    assert bank.set_enabled.call_count == 2
    assert bank.set_enabled.call_args.kwargs["env_ids"] == [1]
    for obj in c.scene.values():
        obj.data.root_link_pose_w.torch[1, 2] -= .09
    assert passed(c)
    tick(c, [("/PenBody_red/", "/RobotLeft/")])
    assert not passed(c)
    tick(c)
    c.obs.impact["red"] = .02
    assert not passed(c)


def test_glasses(episode):
    c = episode(7)
    put(c, "case", [0, 0, 0])
    data = put(c, "glasses", [0, 0, 0])
    c.scene["glasses"].body_names = ["Frame", "LeftTemple", "RightTemple"]
    c.scene["glasses"].joint_names = ["HingeLeft", "HingeRight"]
    data.joint_pos = rows([0., 0.])
    p = Scene.env_origins[1].numpy() + [0, 0, .009]
    links = [np.r_[p, R.identity().as_quat()]]
    for side, sign in (("Left", 1), ("Right", -1)):
        xyz = p + np.array(HINGES[side]) / 1000
        links.append(np.r_[xyz, R.from_euler("x", sign*np.pi/2).as_quat()])
    data.body_link_pose_w = rows(np.array(links))
    tick(c)
    data.joint_pos = rows([np.pi/2, -np.pi/2])
    data.body_link_pose_w.torch[1, :, 2] += .14
    tick(c)
    data.body_link_pose_w.torch[1, :, 2] -= .14
    c.pair_forces["velvet_contact"] = 1.
    tick(c, n=20)
    assert not passed(c)
    tick(c)
    assert passed(c)
    tick(c, [("/RobotLeft/", "/Glasses/")])
    assert not passed(c)


def test_frame(episode):
    c = episode(8)
    p = c.ep_spec.params
    board = np.array([*p["jack_xy"], p["jack_h_m"]])
    r = R.from_euler("z", p["jack_yaw"])
    put(c, "pegboard", board, r)
    upright = r * R.from_euler("y", -np.pi/2)
    put(c, "frame", board + r.apply([-.01, 0, .1008]), upright)
    arm = NS(tool_pos=lambda: torch.zeros(2, 3))
    c.servo = NS(left=arm, right=arm)
    c.pair_forces["frame_pegs"] = 1.
    tick(c, n=29)
    assert not passed(c)
    tick(c)
    assert passed(c)
    c.pair_forces["frame_pegs"] = 0.
    tick(c)
    assert not passed(c)
