"""The entity paths one recording's observation blocks, scene bodies and camera views are logged under.

Each builder turns a name into a path — a name is the contract, a column offset is a position — and refuses a name
that would put the channel in a different branch of the tree than the schema says. Separate from the specs because a
path is built before the channel that holds it exists. ``recording/schema.py`` re-exports these three.
"""

from __future__ import annotations

from sensetwin.learning.recording.schema_names import CAMERA_KINDS


def observation_path(block: str) -> str:
    """Returns the entity path of one observation block.

    Args:
        block: Block name, e.g. ``privileged.cup_pos_in_base``.

    Returns:
        The entity path under ``observation/``.

    Raises:
        ValueError: If the name is empty or contains ``/``, which would put it in a different group of the tree than
            the schema says.
    """
    if not block or "/" in block:
        raise ValueError(f"observation block name {block!r} cannot be an entity path; it must be non-empty and have no '/'")
    return f"observation/{block}"


def scene_path(body: str) -> str:
    """Returns the entity path of one body's pose channel.

    One path per body rather than one wide channel, for the reason a camera view gets one: a column offset into a
    concatenation is a position, and a path is a name. It also lets a reader ask a recording for ``table`` without
    knowing which bodies the recording happens to hold.

    Args:
        body: Body name, as the scene names it — ``robot``, ``table``, ``Cup_red``.

    Returns:
        The entity path under ``scene/``.

    Raises:
        ValueError: If the name is empty or contains ``/``, which would put it in a different branch of the tree than
            the schema says.
    """
    if not body or "/" in body:
        raise ValueError(f"scene body name {body!r} cannot be an entity path; it must be non-empty and have no '/'")
    return f"scene/{body}/pose"


def camera_path(view: str, kind: str, env_index: int | None = None) -> str:
    """Returns the entity path of one camera view's recorded product.

    With one environment's frames written — the ordinary case — the path is ``cameras/<view>/image`` and holds one frame
    per row. With every environment's, each world gets its **own entity**: rerun cannot log a batch of images on one
    entity (``rr.Image`` takes a 2-D or 3-D array and refuses a stack of frames), and one entity per world is also what
    a viewer wants, because it puts each world's camera in the tree under its own name.

    Args:
        view: Camera view name, e.g. ``wrist``.
        kind: One of :data:`CAMERA_KINDS`.
        env_index: Environment the entity belongs to, or ``None`` for the single-environment path.

    Returns:
        The entity path under ``cameras/``.

    Raises:
        ValueError: If the view is empty or contains ``/``, the kind is not one this schema names, or the environment
            index is negative.
    """
    if not view or "/" in view:
        raise ValueError(f"camera view name {view!r} cannot be an entity path; it must be non-empty and have no '/'")
    if kind not in CAMERA_KINDS:
        raise ValueError(f"camera kind {kind!r} is neither of {CAMERA_KINDS}")
    if env_index is not None and int(env_index) < 0:
        raise ValueError(f"camera view {view!r} was asked for environment {env_index}, which is not an index")
    leaves = {"rgb": "image", "depth": "depth", "rgb_hdr": "hdr"}
    leaf = leaves[kind]
    if env_index is None:
        return f"cameras/{view}/{leaf}"
    return f"cameras/{view}/env_{int(env_index)}/{leaf}"


def scene_joint_path(body: str) -> str:
    """The named articulation's complete joint state (docs/learning/recording/README.md)."""
    return scene_path(body).removesuffix("pose")+"joint_position"
