"""Local visible/collision meshes and PBR maps for tasks section 20."""

from assets.cache import cache_root
from deps.audio_tap_assets import body_asset
from tasks.audio_motion.collide_geometry import BLOCKS, block_geometry


def build_assets():
    directory = cache_root() / "models/audio-collide"
    directory.mkdir(parents=True, exist_ok=True)
    return {name: body_asset(v["name"], *block_geometry(name), v["surface"], directory)
            for name, v in BLOCKS.items()}
