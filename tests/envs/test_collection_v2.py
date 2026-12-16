"""CPU tests. Only the dynamics/renderer are substituted in the writer test."""
from types import SimpleNamespace as NS

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import collector_runtime as runtime
from sensetwin.envs.sim2real_bench.collection_evidence import capture_issues, verify_written
from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
from sensetwin.envs.sim2real_bench.collector_audio_fallback import analytic_audio
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


def test_audio_future_has_no_effect_on_prefix():
    t=np.arange(1,25)/30
    def run(later):
        return analytic_audio(NS(),t,np.where(t>.4,later,0.),np.ones(24),np.ones(24),
                              [(.4,later,"impact")],.8,24,2026)
    silent, loud=run(0.),run(1.)
    np.testing.assert_array_equal(silent[:12],loud[:12])
    assert not np.array_equal(silent[12:],loud[12:])


def recording(contract, n):
    c=EpisodeCapture(contract=contract)
    for i in range(n):
        c.states.append(np.ones(8)*i)
        c.actions.append(np.ones(8)*i)
        c.scene.append(np.full((224,224,3),i,np.uint8))
        c.wrist.append(c.scene[-1].copy())
        c.pointcloud.append(np.ones((32,6),np.float32))
        c.proprio_extra.append(np.ones(16))
        c.jaw_force.append(np.ones(6))
        c.contact_aux.append(np.ones(5))
    return c


def test_attempt_uses_controller_from_built_scene(monkeypatch):
    # Each registry lookup creates a new WeldBank. Only the instance which
    # built the scene can operate the pick and tuning-peg constraints.
    import sys
    monkeypatch.setitem(sys.modules, "sensetwin.envs.sensed", NS(sensed_specs=None))
    monkeypatch.setitem(sys.modules, runtime.__package__ + ".benchmark_render", NS(render_metadata=None))
    ctx = NS()
    class FactoryReached(Exception):
        pass
    def bound(context):
        assert context is ctx and context.scripted
        raise FactoryReached
    scene_task = NS(controller_factory=bound)
    duplicate = NS(controller_factory=lambda _: pytest.fail("unbound scene task"))
    env = NS(task=scene_task, reset=lambda **kw: None, context=lambda i: ctx)
    with pytest.raises(FactoryReached):
        runtime._run_attempt(env, duplicate, seed=2026, headless=True, pc_points=32, record_tactile=False)


def test_bad_streams():
    c=recording({"state_mode":"real8"},10)
    c.actions[1][0]=np.nan
    c.wrist.pop()
    c.pointcloud[2][:]=0
    reasons=capture_issues(c,10,False,False)
    assert set(reasons)=={"invalid:actions","length:wrist","empty_geometry"}
    assert "missing_quad_pads" in capture_issues(c,10,True,True)


def test_quad_pad_names_depth_and_saved_wrist_streams(monkeypatch,tmp_path):
    from sensetwin.envs.sim2real_bench.collector_record import record_success
    from sensetwin.envs.sim2real_bench import collector_audio
    from sensetwin.envs.sim2real_bench.collection_evidence import PAD_KEYS
    monkeypatch.setattr(collector_audio,"_worldsonus_available",lambda:False)
    n=9
    contract=dict(collection_split="test", state_mode="real8", tactile_type="gelsight",
                  tactile_repr="diff", tactile_diff_gain=2.)
    c=recording(contract,n)
    c.actions=c.states=[np.ones(14)]*n
    c.wrist_left,c.wrist_right=c.scene,c.scene
    c.tactile_left,c.tactile_right=c.scene,c.scene
    depth=[np.zeros((224,224,1),np.float32)]*n
    c.depth_left,c.depth_right=depth,depth
    c.quad_rgb={k:c.scene for k in PAD_KEYS[0]}
    c.quad_depth={k:depth for k in c.quad_rgb}
    assert not capture_issues(c,n,True,True)
    spec=EpisodeSpec(777,0)
    qa=dict(native_pass=True,reasons=[],reset={"seed": 777})
    result=dict(capture=c,success=True,seed=777,metrics={"collection_v2":qa},
                events=[],times=np.arange(1,n+1)/30,forces=np.ones(n),
                activities=np.ones(n),speeds=np.ones(n),spec=spec)
    (tmp_path/"visuals").mkdir()
    obj=NS(task_id="tac_08_bimanual_bottle_cap",robot_mode="aloha_bimanual",
           modality="tactile",audio_meta=NS(),duration_s=15.)
    with h5py.File(tmp_path/"quad.h5","x") as hf:
        record_success(hf,obj,result,index=0,control_hz=30,driver_dir=tmp_path,
                       out_dir=tmp_path,tactile_type="gelsight")
        path="episode_0000/observation.sensors/tactile:screen_left_l"
        hf.move(path,path+"_unexpected")
        with pytest.raises(ValueError,match="missing bimanual tactile"):
            verify_written(hf,0,n,777)
    c.quad_depth['screen_right_r']=[np.ones((120,160,1))]*n
    assert "depth_shape:pad_rgb:screen_right_r" in capture_issues(c,n,True,True)
    for d in (c.quad_rgb,c.quad_depth):
        d['other']=d.pop('screen_left_l')
    assert 'missing_quad_pads' in capture_issues(c,n,True,True)
