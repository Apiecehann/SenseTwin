"""The names one recording's vocabulary is made of: the version, the encodings, the entity paths and their meanings.

Every path and column here is a string a file is written with and read back by, so a name is the contract and this
module is where the contract is spelled out. The roles, scopes and layouts say what a channel at one of those paths
means. It is separate from the schema document so the vocabulary can be read on its own, and ``recording/schema.py``
re-exports all of it.
"""

from __future__ import annotations

SCHEMA_VERSION: int = 2
"""Version of the layout this module describes [-]. Bumped when a path's *meaning* changes, not when one is added."""

RECORDING_SUFFIX: str = ".rrd"
"""What a recording is called on disk. The rerun SDK's own suffix, so ``rerun <path>`` opens it with no flags."""

CAMERA_SENSOR_KINDS: tuple[str, ...] = ("rgb", "depth")
"""Camera products that represent sensor observations."""

CAMERA_DIAGNOSTIC_KINDS: tuple[str, ...] = ("rgb_hdr",)
"""Camera products retained for diagnosis rather than training."""

CAMERA_KINDS: tuple[str, ...] = (
    *CAMERA_SENSOR_KINDS,
    *CAMERA_DIAGNOSTIC_KINDS,
)
"""Every camera product a recording schema can name."""

ENCODING_JPEG: str = "jpeg"
"""Colour frames stored JPEG-encoded, as rerun's ``EncodedImage``.

Measured over 300 frames of 480x270: **25.7 kB/step** against raw's 391.1 kB/step, at the same cost to log. The price
is one lossy hop, paid when a frame becomes something else — a dataset's video, a panel — and not before.
"""

ENCODING_RAW: str = "raw"
"""Colour frames stored as the renderer's own bytes, as rerun's ``Image``.

Measured over 300 frames of 480x270: **391.1 kB/step**, which is 388.8 kB of pixels plus the SDK's own overhead, and
**3.46 ms/step** against JPEG's 3.71. What it buys is a frame that is bit-identical to what the camera produced, which
is the right choice when the recording is itself the analysis' input rather than something to watch.
"""

FRAME_ENCODINGS: tuple[str, ...] = (ENCODING_JPEG, ENCODING_RAW)
"""The two ways a colour frame can be stored, in the order this repository prefers them."""


class RecordingError(RuntimeError):
    """Raised when a recording cannot be written or read as asked."""

TIMELINE_STEP: str = "step"
"""Timeline of control steps, one row per step [-]. Monotonic, because a vectorised run steps every environment at once."""

TIMELINE_TIME: str = "sim_time"
"""Timeline of simulated seconds, one row per step [s]."""

RUN_SCHEMA: str = "run/schema"
"""Static text: this schema, as JSON, so a reader describes the file from the file."""

RUN_IDENTITY: str = "run/identity"
"""Static text: what the run was, as JSON — the same identity the run directory records."""

RUN_SPEC: str = "run/spec"
"""Static text: what the run's *task* turned out to be, as JSON.

A second static document rather than a field of the first, because it cannot be known when the run starts: the task spec
hash and the observation groups a run ended up with are facts about a **built environment**, and the identity is written
before one exists. A recording that could not say them would make a dataset derived from it differ from the dataset the
run itself wrote, which is the one thing the file is supposed to make unnecessary."""

STATE_JOINT: str = "robot/state/joint_position"
"""``(E, J)`` measured arm joint positions [rad], arm-major."""

STATE_GRIPPER: str = "robot/state/gripper_position"
"""``(E, G)`` measured gripper joint positions [m or rad]."""

STATE_POSE: str = "robot/state/ee_pose"
"""``(E, A * 7)`` measured tool poses: position then ``xyzw`` per arm."""

ACTION_JOINT: str = "robot/action/joint_targets"
"""``(E, J)`` commanded arm joint targets [rad] — the articulation's own target, i.e. what the action term wrote."""

ACTION_GRIPPER: str = "robot/action/gripper"
"""``(E, C)`` commanded gripper channels [-1, 1], one per gripper."""

ACTION_POSE: str = "robot/action/ee_pose"
"""``(E, A * 7)`` tool poses of the commanded joint targets, or absent when forward kinematics was not run."""

EPISODE_ROW: str = "episodes/row"
"""``(E,)`` this row's 0-based index within its episode — the run of rows an episode is."""

EPISODE_EVENT: str = "episodes/event"
"""``(K,)`` one JSON object per episode closed at this step: ``env_id``, ``index``, ``length``, ``success``, extras.

One entity rather than five so that an episode's closing is one line in a viewer's log, and so that the numbers in it
keep the types they were counted with — an environment index and a step count are integers, not the floats an archetype
of scalars would carry them as.
"""

ROLE_STATE: str = "state"
"""A channel of the robot's measured state."""

ROLE_ACTION: str = "action"
"""A channel of what the controller commanded."""

ROLE_OBSERVATION: str = "observation"
"""A channel of the task observation the controller was handed."""

ROLE_DIAGNOSTIC: str = "diagnostic"
"""A channel an *analysis* attached: contact force, the model's plan, whatever a later question needs.

Not a state and not an action, because nothing computes from it: it is in the recording so that the eval can be taken
apart afterwards — what the jaws felt, what the model intended — and a dataset is built without it
(`export.readers.recording` reads the state, action and observation channels by name).
"""

ROLE_SCENE_JOINT: str = "scene_joint"
ROLE_SCENE: str = "scene"
"""A channel of where the scene's own bodies are: one per named body, the robot's root and every rigid object's.

Not `ROLE_STATE`, because it is not the *robot's* measured state and a dataset does not take it — the export layer
reads state channels by name, and a body's pose is not a column a policy is trained on. What it is for is **replaying a
run's geometry without its physics**: writing these poses back and running the kinematics forward draws the recorded
scene again, so one collection can be rendered many times (`docs/learning/recording/README.md`).
"""

SCOPE_ENVIRONMENT: str = "environment"
"""A channel that carries a value for **every** environment [-], so its row holds ``environments * width`` values."""

SCOPE_RECORDED: str = "recorded"
"""A channel that carries a value for the **recorded** environment only [-], so its row holds ``width`` values.

The same world the camera frames are of, which is what makes an analysis possible at all: a force curve or a plan is
interesting next to the video it belongs to, and a chunk for every one of 64 environments is 64 times the file for one
of them to be looked at.
"""

LAYOUT_FLAT: str = "flat"
"""A channel is a plain vector: column ``i`` is ``names[i]`` or has no name."""

LAYOUT_POSE: str = "ee_pose"
"""A channel is a run of poses: 3 position columns then 4 quaternion columns, repeated once per arm or per body."""

SCENE_POSE_WIDTH: int = 7
"""Columns in a scene body's pose channel [-]: three position components [m] then four ``xyzw`` quaternion components."""

ROLE_SENSOR = "sensor"
