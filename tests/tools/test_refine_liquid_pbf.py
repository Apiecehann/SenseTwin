"""PBF contact and optional real solver regression (tasks §22.3)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest


def test_swept_contact_stops_a_particle_crossing_a_thin_wall():
    from deps import liquid_reference_pbf as pbf
    wp=pbf.wp

    @wp.kernel
    def cross_wall(result:wp.array(dtype=wp.vec3),centres:wp.array(dtype=wp.vec3),
                   halves:wp.array(dtype=wp.vec3),rotations:wp.array(dtype=wp.quat)):
        pose=wp.transform(wp.vec3(0.),wp.quat_identity())
        result[0]=pbf.swept_contact(wp.vec3(-1.,0.,1.),wp.vec3(1.,.2,1.),pose,pose,
                                    centres,halves,rotations)

    with wp.ScopedDevice('cpu'):
        result=wp.zeros(1,dtype=wp.vec3)
        centres=wp.array([[0.,0.,1.]],dtype=wp.vec3)
        halves=wp.array([[.05,2.,2.]],dtype=wp.vec3)
        rotations=wp.array([[0.,0.,0.,1.]],dtype=wp.quat)
        wp.launch(cross_wall,1,[result,centres,halves,rotations])
        point=result.numpy()[0]
    assert point[0] <= -.05-float(pbf.R)+1e-5
    assert abs(point[1]-.2)<1e-5  # Tangential motion is retained.


@pytest.mark.slow
def test_pbf_contained_tilt_retains_mass_and_wall_containment(tmp_path):
    if not os.environ.get('OSL_TEST_PBF'):
        pytest.skip('Set OSL_TEST_PBF=1 for the CUDA liquid reference regression')
    root=Path(__file__).resolve().parents[2]
    frames=210
    angle=np.clip((np.arange(frames)-30)/150,0,1)*.8
    poses=np.zeros((frames,1,7))
    poses[:,0,:3]=[.45,-.17,.09]
    poses[:,0,3],poses[:,0,6]=np.sin(angle/2),np.cos(angle/2)
    np.savez_compressed(tmp_path/'rigid.npz',poses=poses,
                        labels=np.array(['/World/envs/env_0/AudioSpecimen']))
    job=dict(task='slosh',frames=frames,fps=30,seed=1043,funnel_panels=[])
    (tmp_path/'job.json').write_text(json.dumps(job))
    subprocess.run([sys.executable,str(root/'deps/liquid_reference_pbf.py'),str(tmp_path/'job.json')],
                   cwd=root,check=True,timeout=300)
    audit=json.loads((tmp_path/'audit.json').read_text())
    assert audit['status']=='particles_simulated' and audit['particles']==16384
    assert audit['volume_m3']==pytest.approx(54.432e-6)
    assert max(frame['side_m'] for frame in audit['frames'])<.001
    assert max(frame['floor_m'] for frame in audit['frames'])<.001
    for frame in range(1,frames+1):
        points=np.load(tmp_path/f'particles/{frame:04d}.npz')['points']
        assert points.shape==(16384,3) and np.isfinite(points).all()
