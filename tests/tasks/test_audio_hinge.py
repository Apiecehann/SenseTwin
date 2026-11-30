"""A handle must leave physical room for both fingers behind the grip bar."""

from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def test_hinge_handle_brackets_leave_the_grasp_opening_clear():
    path = Path(__file__).resolve().parents[2] / "assets/wrappers/audio_hinge.usda"
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    # A 20 mm-wide jaw must fit immediately behind the handle, with a
    # 30 mm vertical finger segment. The old central stem occupied this space.
    lo = np.array((0.150, -0.066, 0.055))
    hi = np.array((0.170, -0.020, 0.125))
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName() == "handle":
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        overlap = np.minimum(hi, box.GetMax()) - np.maximum(lo, box.GetMin())
        assert not np.all(overlap > 0), f"{prim.GetPath()} blocks the grasp opening"
