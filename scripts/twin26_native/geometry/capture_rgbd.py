"""Capture paired RGB/depth before action and all native controls in a separate directory."""
from pathlib import Path
import os
import numpy as np
from PIL import Image
from sensetwin.envs.sim2real_bench.episode_appearance import prepare_episode_views
from sensetwin.envs.sensed import sensed_specs, read_sensed
from sensetwin.envs.sim2real_bench.collector import _build_env
dest=Path(__file__).resolve().parent

def camera_env(task,tag):
    eye,look,fov={'D02':((.96,.51,.48),(.49,.025,.145),55.),
                  'D03':((.45,.84,.43),(.422,.055,.273),59.),
                  'D04':((.824,.714,.535),(.45,-.072,.17),55.)}[tag]
    task.camera_eye,task.camera_lookat,task.camera_fov=eye,look,fov
    return _build_env(task,0,headless=False,tactile_type='none',record_tactile=False,
                      tactile_res=(96,168),camera_profile='task_default',camera_width=224,camera_height=224),None

class Capture:
    def __init__(self,env,c):
        self.env=env
        self.contacts = None
        if os.environ.get('SENSETWIN_COLLECT_CONTACTS') == '1':
            from sensetwin.envs.sim2real_bench.multimodal.newton_trace import NewtonTrace
            self.contacts = NewtonTrace(env)
        self.specs=sensed_specs(env,modalities=('rgb','depth'))
        self.rgb=[];self.depth=[];self.action=[];self.state=[];self.index=[];self.poses=[];self.timing=[]
    def before(self,k):
        assert k==len(self.state)
        self.state.append(self.env.read_state()[0].detach().cpu().numpy().copy())

        obs=read_sensed(self.env,self.specs)
        names=[n.split(':',1)[1] for n in obs if n.startswith('camera:')]
        self.names=sorted(names,key=lambda n:(n!='scene',n))
        if self.contacts is not None:
            self.contacts.before(k, self.names, obs)
        self.poses.append(np.stack([obs['depth:'+v]['pose'][0] for v in self.names]))
        self.timing.append(np.stack([obs['depth:'+v]['timing'][0] for v in self.names]))
        assert self.names[0]=='scene' and len(names)>=2,list(obs)
        im=np.stack([obs['camera:'+v]['values'][0] for v in self.names])
        z=np.stack([obs['depth:'+v]['values'][0] for v in self.names])
        assert im.dtype==np.uint8 and im.shape==(len(names),224,224,3) and z.shape==(len(names),224,224,2)
        valid=(z[...,1]>.5)&np.isfinite(z[...,0])&(z[...,0]>0)&(z[...,0]<65)
        self.rgb.append(im.copy());self.depth.append(np.rint(np.where(valid,z[...,0],0)*1000).astype('u2'));self.index.append(k)
        if k==0:print('FRAME',self.names,im.std(),valid.mean(),flush=True)
    def advance(self,k):
        self.action.append(self.env.read_state_action(0)[1].copy())
        self.env.advance(render=True)
    def save(self,folder):
        folder.mkdir(exist_ok=True,parents=True)
        assert len(self.state)==len(self.action) and len(self.index)==len(self.rgb)
        if self.contacts is not None:
            self.contacts.save(folder)
        Image.fromarray(np.hstack(self.rgb[0])).save(folder/'start.jpg',quality=92)
        np.savez_compressed(folder/'pilot.npz',x=self.state,action=self.action,index=self.index,rgb=self.rgb,depth_mm=self.depth,cameras=self.names,
            pose_xyzw=self.poses,timing=self.timing,specs=__import__('json').dumps(self.specs,default=lambda a:a.tolist()))
