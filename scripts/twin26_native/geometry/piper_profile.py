"""Twin26 PiPER model for all nine two-arm simulations. Joint names retain the existing ABI."""
from dataclasses import replace
import json
from pathlib import Path

from sensetwin.robots.aloha_usd import ARM_JOINTS, GRIPPER_JOINTS

TASKS = frozenset(('3d_06_bimanual_pen_capping',))

def active(task):
    return task.robot_mode == "aloha_bimanual" and task.task_id in TASKS

def model():
    folder = Path(__file__).with_name("piper_neote_v1")
    return folder, json.loads((folder/"dimensions.json").read_text()), json.loads((folder/"ready.json").read_text())

def configure(attrs):
    folder, dim, ready = model()
    for side, sign in (("left", 1), ("right", -1)):
        arm = attrs["robot_"+side]
        arm.spawn.usd_path = str(folder/"piper_neote.usdc")
        arm.init_state.pos = (dim["base_x"], sign*dim["span"]/2, dim["base_height"])
        arm.init_state.joint_pos = dict(zip((*ARM_JOINTS,*GRIPPER_JOINTS), ready[side], strict=True))

def configure_servo(servo):
    _, dim, ready = model()
    for arm in (servo.left, servo.right):
        arm.neote_offset = (dim["touch_x"], 0., 0.)
        arm.neote_slide_limit = .035
        arm.tool = replace(arm.tool, local_offset=arm.neote_offset)
        arm.piper_home = ready["left" if arm is servo.left else "right"]
    servo.piper_ready = ready
    servo.piper_cant = float(dim["grasp_cant_rad"])
