"""Square towel appearance retains both faces without unstable subpixel curves."""
import numpy as np
from pxr import Usd,UsdGeom,UsdShade
from PIL import Image
from deps.towel_visual import TowelVisual
from tasks.audio_soft.sheet_geometry import grid_mesh


def test_filtered_fabric_keeps_thickness_both_faces_and_attached_detail(tmp_path):
    x,y=np.meshgrid(np.linspace(-.185,.185,5),np.linspace(-.185,.185,5),indexing='ij')
    q,faces=grid_mesh(x,y,np.full_like(x,.024))
    cfg=dict(grid=[5,5],size_m=[.37,.37],seed=31,terry_spacing_m=.0013,
             terry_height_m=.001,terry_yarn_width_m=.00038,
             render_thickness_m=.0036,collision_thickness_m=.004,pile_mode='filtered')
    stage=Usd.Stage.CreateInMemory();visual=TowelVisual(stage,cfg,q,faces,tmp_path)
    assert not any(prim.IsA(UsdGeom.BasisCurves) for prim in stage.Traverse())
    front=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Towel/Front'))
    reverse=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Towel/Reverse'))
    assert len(front.GetPointsAttr().Get())==len(reverse.GetPointsAttr().Get())==25
    np.testing.assert_allclose(np.asarray(front.GetPointsAttr().Get())[:,2]-
                               np.asarray(reverse.GetPointsAttr().Get())[:,2],.0036,atol=1e-7)
    assert np.asarray(front.GetNormalsAttr().Get())[:,2].min()>.99
    assert np.asarray(reverse.GetNormalsAttr().Get())[:,2].max()<-.99
    for label in ('Front','Reverse'):
        normal=UsdShade.Shader(stage.GetPrimAtPath('/World/Looks/'+label+'/Normal'))
        assert normal.GetInput('sourceColorSpace').Get()=='raw'
        with Image.open(normal.GetInput('file').Get().path) as image:
            assert image.size==(1536,1536)
            assert np.asarray(image)[:,:,2].min()>245
    # Repeating one state cannot regenerate randomized per-frame geometry.
    first=[value.copy() for _,_,value in visual.updates]
    visual.update(q)
    for original,(_,_,current) in zip(first,visual.updates):
        np.testing.assert_array_equal(original,current)
