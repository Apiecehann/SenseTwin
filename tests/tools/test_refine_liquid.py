"""A separate fluid reference must not overwrite or silently recalculate its source."""
from pathlib import Path
import pytest
from tools.refine_liquid import main


@pytest.mark.parametrize('voxel', ['nan','0','0.1','6'])
def test_invalid_resolution_creates_no_output(tmp_path, voxel):
    out = tmp_path/'reference'
    with pytest.raises(ValueError,match='spacing'):
        main(['--recording',str(tmp_path/'source/recording.rrd'),'--task-config','unused.yml',
              '--out',str(out),'--voxel-mm',voxel])
    assert not out.exists()


def test_source_directory_cannot_be_the_reference_output(tmp_path):
    source = tmp_path/'recording.rrd'
    source.write_bytes(b'original recording')
    with pytest.raises(ValueError,match='separate'):
        main(['--recording',str(source),'--task-config','unused.yml','--out',str(tmp_path)])
    assert source.read_bytes() == b'original recording'
    assert list(tmp_path.iterdir()) == [source]


def test_render_resume_does_not_build_a_simulation(tmp_path,monkeypatch):
    from tools import refine_liquid
    calls = []
    out = tmp_path/'reference'
    out.mkdir()
    (out/'job.json').write_text('{"solver":"FLIP"}')
    monkeypatch.setattr(refine_liquid.shutil,'which',lambda _:str(tmp_path/'blender'))
    monkeypatch.setattr(refine_liquid.subprocess,'run',lambda command,**kwargs:calls.append((command,kwargs)))
    main(['--recording',str(tmp_path/'source/recording.rrd'),'--task-config','unused.yml',
          '--out',str(tmp_path/'reference'),'--stage','render'])
    assert len(calls)==1
    command,kwargs=calls[0]
    assert command[-1]=='render' and command[-2]==str(tmp_path/'reference/job.json')
    assert kwargs['check'] is True
    assert command[command.index('--python-exit-code')+1] == '1'


def test_pbf_resume_uses_saved_solver_and_project_python(tmp_path,monkeypatch):
    from tools import refine_liquid
    import sys
    out=tmp_path/'reference'
    out.mkdir()
    (out/'job.json').write_text('{"solver":"PBF"}')
    calls=[]
    monkeypatch.setattr(refine_liquid.shutil,'which',lambda _:str(tmp_path/'blender'))
    monkeypatch.setattr(refine_liquid.subprocess,'run',lambda command,**kwargs:calls.append(command))
    main(['--recording',str(tmp_path/'source/recording.rrd'),'--task-config','unused.yml',
          '--out',str(out),'--stage','simulate'])
    assert len(calls)==1 and calls[0][0]==sys.executable
    assert calls[0][1].endswith('liquid_reference_pbf.py')
    assert calls[0][2]==str(out/'job.json')


def test_uniform_translation_preserves_gravity_and_relative_boundaries():
    import numpy as np
    from deps.liquid_reference_motion import translating_frame
    t=np.arange(30)/30
    positions=np.column_stack((.4+.2*t, .1-.3*t, .2+.1*t))
    shift,gravity=translating_frame(positions,30)
    np.testing.assert_allclose(gravity,np.tile([0,0,-9.81],(30,1)),atol=1e-11)
    fixed=np.array([.5,.1,.007])
    np.testing.assert_allclose((fixed-shift)-(positions-shift),fixed-positions,atol=1e-14)
    np.testing.assert_allclose(positions-shift+shift,positions,atol=1e-14)


def test_accelerating_translation_uses_inertial_acceleration():
    import numpy as np
    from deps.liquid_reference_motion import translating_frame
    t=np.arange(30)/30
    acceleration=np.array([.2,-.4,.6])
    positions=.5*t[:,None]**2*acceleration
    _,gravity=translating_frame(positions,30)
    np.testing.assert_allclose(gravity,np.tile(np.array([0,0,-9.81])-acceleration,(30,1)),atol=1e-11)


def test_rigid_boundary_velocity_matches_translating_rotating_points():
    import numpy as np
    from deps.liquid_reference_boundary import motion_at
    fps, rate = 30, .16
    t = np.arange(40)/fps
    poses = np.zeros((len(t),7))
    poses[:,:3] = [.4,-.2,.1]+t[:,None]*np.array([.1,-.03,.04])
    poses[:,3],poses[:,6] = np.sin(rate*t/2),np.cos(rate*t/2)
    poses[::2,3:] *= -1  # Quaternion signs must not introduce angular jumps.
    position,rotation,velocity,omega = motion_at(poses,15.5,fps)
    np.testing.assert_allclose(velocity,[.1,-.03,.04],atol=1e-12)
    np.testing.assert_allclose(omega,[rate,0,0],atol=1e-6)
    point = np.array([.01,.02,-.03])
    dt = 1e-5
    before = motion_at(poses,15.5-dt*fps,fps)
    after = motion_at(poses,15.5+dt*fps,fps)
    measured = (after[0]+after[1]@point-before[0]-before[1]@point)/(2*dt)
    np.testing.assert_allclose(velocity+np.cross(omega,rotation@point),measured,atol=1e-9)


def test_vessel_distance_distinguishes_water_space_solid_walls_and_open_rim():
    import numpy as np
    from deps.liquid_reference_boundary import vessel_distance
    points = np.array([[0,0,0],[.028,0,0],[0,0,-.04],[0,0,.05],[.04,0,0]])
    np.testing.assert_allclose(vessel_distance(points,.025),
                               [.025,-.003,-.003,np.hypot(.025,.01),.009],atol=1e-12)


def test_receiving_bounds_cover_every_wet_position_and_open_before_discharge():
    import numpy as np
    from deps.liquid_reference_motion import receiver_sweep
    poses = np.zeros((5,7))
    poses[:,6] = 1
    poses[2:,3],poses[2:,6] = np.sin(.2),np.cos(.2)
    shift = np.array([[0,0,0],[0,.1,.1],[0,.3,.2],[.01,.35,.2],[0,.32,.2]])
    gravity = np.tile([0,0,-9.81],(5,1))
    lo,hi,first = receiver_sweep(poses,shift,gravity,'pour')
    assert first == 2
    for offset in shift[2:]:
        assert (lo <= np.array([.39,-.01,-.01])-offset+1e-12).all()
        assert (hi >= np.array([.61,.21,.11])-offset-1e-12).all()
    gravity[0,0] = 4
    _,hi,first = receiver_sweep(poses,shift,gravity,'pour')
    assert first == 0 and hi[1] >= .21
