"""CPU tests. Only the dynamics/renderer are substituted in the writer test."""
from types import SimpleNamespace as NS
from collections import Counter
import json

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import collector_runtime as runtime
from sensetwin.envs.sim2real_bench.collection_evidence import (
    Evidence, SwipeTrace, capture_issues, physics_checks, verify_written,
)
from sensetwin.envs.sim2real_bench.collection_v2 import (
    Quotas, PROTOCOL, SPLITS, AXES, PERMS, checked_spec, summarize, task_code,
)
from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
from sensetwin.envs.sim2real_bench.collector_audio_fallback import analytic_audio
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


def cans(rng, variant, seed):
    return EpisodeSpec(seed, variant, robot_joint_noise={"robot": rng.normal(size=7).tolist()},
                       params={"contents": rng.permutation(3).tolist()})


def task():
    return NS(task_id="aud_03_shake_classify_canister", robot_mode="franka_robotiq",
              sample_episode=cans, modality="audio", audio_meta=NS(), duration_s=32)


def test_repeatability_quota_and_split_isolation():
    assert SPLITS == ("train", "test")
    with pytest.raises(ValueError, match="invalid split"):
        Quotas(task(), 0, "val", 2026, 1, 3)
    seen = set()
    for split in SPLITS:
        counts = Counter()
        for v, (size, offset) in enumerate(((34, 0), (33, 34), (33, 67))):
            a, b = [Quotas(task(), v, split, 2026, size, 3, prior_slots=offset) for _ in range(2)]
            while a.pending:
                draw = a.draw()
                assert draw == b.draw()
                offset = 0 if split == "train" else 1_400_000_000
                assert offset <= draw.seed < offset + 700_000_000
                assert draw.seed not in seen
                seen.add(draw.seed)
                contents = tuple(draw.spec["params"]["contents"])
                assert PERMS[draw.cell] == contents
                counts[contents] += 1
        assert sorted(counts.values()) == [16,16,17,17,17,17]


def test_hard_slots_do_not_turn_into_easy_slots():
    plan = Quotas(task(), 0, "train", 2026, 12, 3)
    totals = Counter()
    while plan.pending:
        d = plan.draw()
        totals[d.cell] += 1
        plan.finish(d, d.cell != 2)
    assert totals[2] == 6 and sum(totals.values()) == 16


def test_reset_fail_closed():
    assert len(AXES) == 25
    with pytest.raises(ValueError, match="spatula"):
        task_code("aud_04_spatula_scrape")
    s = cans(np.random.default_rng(1), 0, 1)
    with pytest.raises(ValueError):
        checked_spec(s, 2, 0)
    s.params["nan"] = np.nan
    with pytest.raises(ValueError):
        checked_spec(s, 1, 0)
    s.params = {}
    s.entity_poses["tin_1"] = (0,)*7
    with pytest.raises(ValueError):
        checked_spec(s, 1, 0)


def test_brief_good_pose_cannot_hide_motion_or_missing_support():
    stable, moving, missing = [Evidence("D08") for _ in range(3)]
    for i in range(8):
        stable.push({"frame": [1., 0., .2]}, {"frame_pegs": .5})
        moving.push({"frame": [1., 0., .2 if i==7 else .21]}, {"frame_pegs": .5})
        missing.push({"frame": [1., 0., .2]}, {"frame_pegs": .5 if i==7 else 0.})
    assert not stable.inspect()[0]
    assert "moving:frame" in moving.inspect()[0]
    assert "unsupported:frame_pegs" in missing.inspect()[0]


@pytest.mark.parametrize("change", ["missing","bad","loaded","no_contact","ok"])
def test_unload_after_press(change):
    e = Evidence("O03")
    for i in range(12):
        poses = {k: np.zeros(3) for k in e.targets}
        if change == "missing":
            del poses["wing_right"]
        if change == "bad":
            poses["box_lid"][0] = np.nan
        press = (i<3 and change!="no_contact") or change=="loaded"
        e.push(poses, {k: float(press) for k in e.pairs})
    assert bool(e.inspect()[0]) == (change!="ok")


@pytest.mark.parametrize("delay,expected", [(-.001,False),(0.,True),(1.,True),(1.0001,False)])
def test_release_cannot_precede_click(delay, expected):
    ctx=NS(click_time_s=1.,release_time_s=1.+delay,slot_ends=(True,True),slot_rebounded=False)
    assert physics_checks("O02",ctx,{})["unload_after_click"] is expected


@pytest.mark.parametrize("mode", ["complete","no_entry","air","backwards","jump","weak","no_exit","split","early","jump_exit"])
def test_swipe_cannot_splice_disconnected_crossings(mode):
    detector = SwipeTrace()
    ys = np.arange(-85, 120, 2)/1000.
    if mode=="no_entry":ys=ys[15:]
    if mode=="backwards":ys[50] -= .012
    if mode=="jump":ys=ys[(ys<-.016)|(ys>.016)]
    if mode=="no_exit":ys=ys[ys<=.110]
    for y in ys:
        load = mode!="weak" and abs(y)<.024
        if mode=="split" and abs(y)<.002:load=False
        if mode=="early":load=y<-.04
        if mode=="jump_exit" and y>.115:y+=.04
        detector.observe(y, y<=.114 and not (mode=="air" and abs(y)<.004),
                         .1 if load else 0.)
    assert detector.complete == (mode=="complete")


@pytest.mark.parametrize("mode,expected", [
    ("after_centre", True), ("before_centre", True), ("after_card", False),
    ("two_short_runs", False), ("static_load", False), ("leaves_rail", False),
])
def test_swipe_head_contact_uses_card_extent_and_forward_travel(mode,expected):
    detector = SwipeTrace()
    for mm in range(-115, 121):
        loaded = 5 <= mm <= 30
        if mode == "before_centre":
            loaded = -30 <= mm <= -5
        elif mode == "after_card":
            loaded = 42 <= mm <= 70
        elif mode == "two_short_runs":
            loaded = 3 <= mm <= 10 or 12 <= mm <= 22
        elif mode == "static_load":
            if mm == 5:
                for _ in range(30):
                    detector.observe(.005, True, .1)
            loaded = False
        in_slot = abs(mm) <= 114 and not (mode == "leaves_rail" and mm == 33)
        detector.observe(mm*.001, in_slot, .1 if loaded else 0.)
    assert detector.complete is expected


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


def test_admission_to_hdf5_and_sensor_timing(monkeypatch,tmp_path):
    from sensetwin.envs.sim2real_bench import collector_audio
    monkeypatch.setattr(collector_audio,"_worldsonus_available",lambda:False)
    env=NS(sim2real_contract=dict(collection_split="train", planned_counts={"0":2},
                                collection_protocol=PROTOCOL, state_mode="real8",observation_phase="post_action"))
    env.context=lambda i:env
    n=12
    def attempt(env,task,*,draw,seed,**kwargs):
        env.ep_spec=cans(np.random.default_rng(seed),0,seed)
        capture=recording(env.sim2real_contract,n)
        evidence=Evidence("A03")
        for _ in range(n):
            evidence.push({k:[.4,0.,.001] for k in evidence.targets},{})
        if draw.slot==0 and draw.attempt==0:
            capture.pointcloud[-1][:]=0.
        return dict(success=True,seed=seed,metrics={},capture=capture,elapsed_s=1,
                    events=[(.2,.01,"tap")],times=np.arange(1,n+1)/30,forces=np.ones(n),
                    activities=np.ones(n),speeds=np.ones(n),spec=env.ep_spec,
                    evidence_v2=evidence.inspect(),checks_v2={})
    monkeypatch.setattr(runtime,"_run_attempt",attempt)
    (tmp_path/"visuals").mkdir()
    path=tmp_path/"data.h5"
    with h5py.File(path,"x") as hf:
        saved,attempts,rows=runtime.run_collection_variant(
            env,task(),need=2,variant_id=0,base_seed=2026,max_attempts_per_ep=2,
            out_dir=tmp_path,driver_dir=tmp_path,writer=hf,headless=False,pc_points=32,
            tactile_type="none",record_tactile=False)
    with np.load(tmp_path/"ep_0000_driver.npz") as driver:
        assert driver["duration_s"].item()==n/30
        assert driver["episode_seed"].item()==rows[1]["seed"]
        assert driver["audio_backend"].item()=="analytic"
        assert "tap" in driver["impulse_labels"]
    assert (saved,attempts)==(2,3)
    assert [r["saved_idx"] for r in rows]==[None,0,1]
    assert summarize(rows)["rejections"]=={"empty_geometry":1}
    with h5py.File(path,"r+") as hf:
        doc=json.loads(hf.attrs["manifest"])
        assert doc["num_episodes"]==2 and doc["chunk_size"]==8
        assert doc["observation_phase"]=="post_action"
        for i in (0,1):
            seed=rows[i+1]["seed"]
            verify_written(hf,i,n,seed)
            grp=hf[f"episode_{i:04d}"]
            assert "diagnostics:contact_aux" not in grp["observation.sensors"]
            assert grp["assessment/contact_aux/values"].shape==(n,5)
            meta=json.loads(grp.attrs["meta"])
            assert len(meta["metrics"]["collection_v2"]["reset"]["robot_joint_noise"]["robot"])==7
        grp["observation.sensors/audio:mic/timing"][6,1]+=1/30
        with pytest.raises(ValueError,match="misaligned"):
            verify_written(hf,i,n,seed)


def test_prefill_and_flow_crossed():
    def sample(rng,v,s):
        return EpisodeSpec(s,v,params=dict(pre_fill_drops=int(rng.choice([0,2,4]))))
    t=NS(task_id="aud_01_pour",sample_episode=sample)
    plan=Quotas(t,0,"train",300,27,1)
    assert Counter(plan.draw().cell for _ in range(27))=={i:3 for i in range(9)}


def test_transfer_not_finished_or_spilled():
    c=NS(ep_spec=NS(params={"pre_fill_drops":4}),next_parcel=15,arrivals=0,
         pinch_loads=[[.03, .04]],handle_locked=False,release_up=1.,
         target_parcels=15,in_flight=set(),received=set(range(15)),pour_ticks=3,
         wetting_points={str(i):[0.,0.,0.] for i in range(4,15)})
    assert all(physics_checks("A01",c,{}).values())
    c.in_flight.add(14)
    c.received.remove(14)
    assert not physics_checks("A01",c,{})["mass_consistent"]
    c.in_flight.clear()
    assert not physics_checks("A01",c,{})["mass_consistent"]
    c.received.add(17)
    assert not physics_checks("A01",c,{})["mass_consistent"]


@pytest.mark.parametrize("loads,locked,up,contact,released", [
    ([[0.,0.]] * 12, False, 1., False, True),
    ([[.08,0.],[0.,0.]], False, 1., False, True),
    ([], False, None, False, False),
    ([[.04,np.nan]], False, 1., False, True),
    ([[.04,0.]], False, 1., True, True),
    ([[.04,.06]], True, None, True, False),
])
def test_pour_requires_contact_before_weld_and_release(loads,locked,up,contact,released):
    c=NS(ep_spec=NS(params={"pre_fill_drops":0}), next_parcel=15, target_parcels=15,
         in_flight=set(),received=set(range(15)),pour_ticks=3,
         wetting_points={str(i):[0.,0.,0.] for i in range(15)},
         pinch_loads=loads,handle_locked=locked,release_up=up)
    checks=physics_checks("A01",c,{})
    assert checks["mass_consistent"] and checks["volume_in_range"]
    assert checks["handle_contact_at_lock"] is contact
    assert checks["released_pitcher"] is released


def test_drill_requires_tip_alignment_and_load():
    from sensetwin.envs.sim2real_bench.collection_mechanisms import drive_engaged
    n=np.array([0.,0.,1.])
    assert drive_engaged([0.,0.,.002],n,n,.3)
    assert not drive_engaged([0.,0.,.002],n,n,0.)
    assert not drive_engaged([.008,0.,.002],n,n,.4)
    assert not drive_engaged([0.,0.,.032],n,n,.4)
    assert not drive_engaged([0.,0.,.001],-n,n,.4)


def test_socket_two_distinct_ends_and_unload():
    from scipy.spatial.transform import Rotation
    from sensetwin.envs.sim2real_bench.collection_mechanisms import observe_socket
    c=NS(slot_contact_ticks=0, latch_clicked=False, slot_rebounded=False, release_time_s=None,
         emit=lambda *_:None,time_s=1.)
    tip=Rotation.from_euler('x',.078).as_matrix()
    deck=Rotation.from_euler('yx',[.16,.21]).as_matrix()
    def step(rot, gap=.008, load=.4):
        c.time_s+=1/30
        return observe_socket(c,deck@[0.,0.,.032],deck@rot,deck,load,gap,.096)
    assert not all(step(tip))
    assert not all(step(tip))
    step(np.eye(3),load=0)
    assert not c.latch_clicked
    step(np.eye(3))
    step(np.eye(3))
    assert c.latch_clicked and c.release_time_s is None
    step(np.eye(3),.06)
    assert 0 < c.release_time_s-c.click_time_s < 1.
    step(tip)
    assert c.slot_rebounded


def test_lid_no_phase_only_snap_or_one_sided_press():
    from sensetwin.envs.sim2real_bench.collection_mechanisms import advance_lid
    c=NS(lid_dx=.006,lid_dy=.004,lid_dh=.0055,ang_front=1.,ang_right=1.,
         front_snapped=False,right_snapped=False,seal_compressed=False,
         tab_xy=None,peak_seal_force_n=0.,emit=lambda *_:None,
         pair_forces=dict(finger_lid=0.,finger_front=0.,finger_right=0.))
    assert not advance_lid(c,0,0,.025,0)
    c.pair_forces["finger_lid"]=2.
    advance_lid(c,.006,.004,.034,0)
    advance_lid(c,0,0,.025,0)
    assert c.seal_compressed
    c.pair_forces["finger_lid"]=0.
    c.pair_forces["finger_front"]=2.
    assert not advance_lid(c,0,-.07,.010,0)
    advance_lid(c,-.08,0,.010,0)
    assert c.front_snapped and not c.right_snapped
    c.pair_forces["finger_right"]=2.
    advance_lid(c,0,-.07,.010,0)
    assert c.right_snapped


def test_stapling_order_and_loss_of_alignment():
    from sensetwin.envs.sim2real_bench.collection_mechanisms import Cycle
    s=Cycle()
    x=(0,.08,.025)
    s.staple(x,0,True,False)
    s.staple(x,.24,True,False)
    s.staple((.05,.08,.025),0,True,False)
    assert not s.steps
    for a in (.24,.02,.24):
        s.staple(x,a,True,False)
    assert s.stage==3
    s.staple((.1,.2,.005),.24,False,True)
    assert s.stage==4


def test_seated_battery_requires_separate_test_and_release():
    from sensetwin.envs.sim2real_bench.collection_mechanisms import Cycle
    s=Cycle()
    x=(0,-.0225,.0268)
    s.battery(x,.003,.0,False)
    s.battery(x,.002,.002,True)
    assert s.stage==0
    for compression,button in [(.003,0),(.002,0),(.002,.002)]:
        s.battery(x,compression,button,True)
    assert s.stage==3
    s.battery(x,.002,0,False)
    assert s.stage==4
    s.battery((.06,-.0225,.0268),.002,0,False)
    assert s.stage==0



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
    qa=dict(native_pass=True,reasons=[],reset=checked_spec(spec,777,0))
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


def test_v2_is_a_collection_only_option():
    from scripts.bench import build_parser, main
    args=build_parser().parse_args(["collect",task().task_id,"--collection-v2","test"])
    assert args.collection_v2=="test" and args.suite=="manip"
    with pytest.raises(SystemExit) as err:
        main(["run",task().task_id,"--collection-v2","train"])
    assert err.value.code==2
    with pytest.raises(SystemExit) as err:
        main(["collect", task().task_id, "--collection-v2", "val"])
    assert err.value.code==2



def test_peg_must_be_unloaded_at_target():
    e=Evidence("A05")
    for i in range(12):
        e.push({}, dict(peg_left=float(i<3),peg_right=float(i<3 or i==11)))
    assert e.inspect()[0]==["still_holding_peg"]
    for i in range(8):
        e.push({}, dict(peg_left=0.,peg_right=0.))
    assert not e.inspect()[0]
    c=NS(ep_spec=NS(params={"target_hz":440.}),bearing_hz=440.,clutched=True,gear_parked=False)
    assert not physics_checks("A05",c,{})["released_tuning"]
    c.clutched=False
    c.gear_parked=True
    assert physics_checks("A05",c,{})["released_tuning"]


def test_zipper_needs_reversal_then_lift_and_resume_in_trace():
    from sensetwin.envs.sim2real_bench.collection_evidence import observed_recovery
    a=np.array([[i/30,2.,2.,1.,1.,f,z,0.,p] for i,(f,z,p) in enumerate([
        (.5,.079,.03),(.8,.079,.08),(-.2,.079,.08),(-.1,.081,.071),(.2,.079,.154)])])
    assert observed_recovery(a,.0775,.155)
    for i,j,x in [(2,1,0.),(2,5,.2),(3,6,.079),(3,8,.077),(4,8,.14),(4,0,.01)]:
        b=a.copy()
        b[i,j]=x
        assert not observed_recovery(b,.0775,.155)
