"""Every recorded frame matters, including frames between former sample points."""
from types import SimpleNamespace
import io
import numpy as np
from PIL import Image
from tools import daily_archive


def jpeg(array):
    stream=io.BytesIO();Image.fromarray(array).save(stream,format='JPEG');return stream.getvalue()


def test_gray_frame_between_sample_points_is_rejected(monkeypatch,tmp_path):
    image=np.zeros((720,960,3),np.uint8);image[:,:480]=200
    good=jpeg(image);bad=jpeg(np.full_like(image,100));count=18
    timing=np.c_[np.arange(count)/30,np.arange(count)/30,np.arange(count)/30,np.ones(count)][:,None]
    pose=np.tile([0,0,0,0,0,0,1],(count,1,1))
    frames=[good]*count;frames[1]=bad
    channels={f'diagnostics/daily/camera/{view}/{kind}':value for view in ('scene','wrist')
              for kind,value in [('timing',timing),('pose',pose)]}
    recording=SimpleNamespace(events=[SimpleNamespace(success=True)],steps=np.arange(count),rows=count,fps=30.,
                               channels=channels,images={'scene':[frames],'wrist':[[good]*count]})
    monkeypatch.setattr(daily_archive,'read_recording',lambda path:recording)
    terminal={'physics_time':np.array(count/30)}
    for view in ('scene','wrist'):
        terminal[f'camera_{view}_rgb']=image[None]
        terminal[f'camera_{view}_timing']=np.array([[count/30]*3+[1.]])
    np.savez_compressed(tmp_path/'terminal-state.npz',**terminal)
    _,quality=daily_archive.audit(tmp_path/'recording.rrd',tmp_path)
    assert quality['physical_success']
    assert not quality['data_quality_pass']
    assert quality['errors']==['scene:invalid_frame:1']
