"""Display constraints must stay bounded and preserve native particle semantics."""
import gzip
import json
import math
import struct
import numpy as np
import pytest
from deps.liquid_reference_surface import active_particles, fit_isovalue, mesh_volume


@pytest.mark.parametrize('last_count',[201,197])
def test_surface_does_not_hide_marker_creation_or_loss(tmp_path,last_count):
    from deps.liquid_reference_surface import reconstruct_surface
    status=tmp_path/'liquid.json'
    original=json.dumps(dict(status='simulated',source_recording_sha256='source',
                             particle_min=0,particle_band_width=0))
    status.write_text(original)
    particles=tmp_path/'fluid-cache/data'
    particles.mkdir(parents=True)
    for frame,count in ((1,200),(2,last_count)):
        with gzip.open(particles/f'pp_{frame:04d}.uni','wb') as stream:
            stream.write(b'PB02'+struct.pack('<6i',count,10,10,10,0,16)+bytes(264))
            stream.write(bytes(count*16))
    with pytest.raises(ValueError,match='added particles or lost'):
        reconstruct_surface(dict(frames=2,source_recording_sha256='source'),tmp_path,None,[])
    assert status.read_text()==original


def test_surface_stage_refuses_a_live_simulation_without_touching_its_cache(tmp_path):
    from deps.liquid_reference_surface import reconstruct_surface
    status=tmp_path/'liquid.json'
    original=json.dumps({'status':'simulating'})
    status.write_text(original)
    with pytest.raises(ValueError,match='completed native simulation'):
        reconstruct_surface({},tmp_path,None,[])
    assert status.read_text()==original


def test_mesh_volume_uses_closed_geometry_and_physical_scale(tmp_path):
    vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype='<f4')+[12,-8,5]
    faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype='<i4')
    path=tmp_path/'tetra.bobj.gz'
    with gzip.open(path,'wb') as stream:
        stream.write(struct.pack('<i',4)+vertices.astype('<f4').tobytes())
        stream.write(struct.pack('<i',4)+np.zeros((4,3),dtype='<f4').tobytes())
        stream.write(struct.pack('<i',4)+faces.tobytes())
    assert mesh_volume(path,2)==pytest.approx(8/6)


def test_isovalue_fit_matches_an_analytic_sphere():
    target=4*math.pi/3
    offset,volume=fit_isovalue(lambda d:4*math.pi/3*(2-d)**3,target)
    assert offset==pytest.approx(1,abs=.0004)
    assert volume==pytest.approx(target,rel=.001)


def test_isovalue_fit_rejects_an_unattainable_volume():
    with pytest.raises(ValueError,match='permitted surface displacement'):
        fit_isovalue(lambda d:max(0,1-d),100)


def test_particle_reader_keeps_new_particles_and_excludes_deleted_ones(tmp_path):
    records=np.zeros(3,dtype=[('position','<f4',3),('flags','<i4')])
    records['position']=[[1,2,3],[4,5,6],[100,200,300]]
    records['flags']=[0,1,1<<10]
    path=tmp_path/'particles.uni'
    with gzip.open(path,'wb') as stream:
        stream.write(b'PB02'+struct.pack('<6i',3,10,10,10,0,16)+bytes(264))
        stream.write(records.tobytes())
    np.testing.assert_array_equal(active_particles(path),[[1,2,3],[4,5,6]])
