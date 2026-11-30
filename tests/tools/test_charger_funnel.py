"""Socket-frame approach geometry, masks, physical thresholds and benchmark selection."""
import numpy as np
import pytest

from control.charger_funnel import residual_fraction, sample_entry
from tools.charger_funnel_audit import funnel_mask
from tools.score_charger_action_heads import physical_finish, select_replan


@pytest.mark.parametrize('direct', [False, True])
def test_random_entry_and_throat(direct):
    rng = np.random.default_rng(123)
    entries = np.array([sample_entry(rng, direct) for _ in range(80)])
    h,x,y,yaw = entries.T
    lo,hi = (.030,.040) if direct else (.028,.036)
    rlo,rhi = (.001,.0035) if direct else (.0008,.003)
    assert np.all((lo<=h)&(h<=hi)) and np.all((rlo<=np.hypot(x,y))&(np.hypot(x,y)<=rhi))
    assert np.max(np.abs(np.rad2deg(yaw))) <= (2.5 if direct else 2)
    assert np.unique(h).size == len(h)
    for top in h:
        assert residual_fraction(top,top)==1 and residual_fraction(.0235,top)==0
        assert residual_fraction((.0235+top)/2,top)==pytest.approx(.5**1.8)


def test_wait_trimming_and_recovery_labels():
    rows = [dict(label='expert', motion='pickup') for _ in range(8)]
    rows += [dict(label='probe',motion='funnel_insert')]*3 + [dict(label='recovery',motion='unload_to_funnel')]*4
    a=np.zeros((len(rows),8))
    a[:3,7]=[1,.5,0]
    a[3:,7]=-1
    assert funnel_mask(rows,a).tolist()==[True]*4+[False]*2+[True]*2+[False]*3+[True]*4


def test_physical_thresholds_and_tie_order():
    assert physical_finish(.060,.91,.131)['success']
    assert not any(physical_finish(*row)['success'] for row in [(.061,1,.14),(.060,.9,.14),(.06,1,.13)])
    def rows(seats, physical, dist):
        return [dict(seed=20363114+i, online_seating=i<seats, physical=dict(success=i<physical),
                     final_3d_mm=dist) for i in range(5)]
    for left,right,expected in [(rows(1,0,5),rows(0,5,0),4), (rows(1,1,5),rows(1,2,10),8),
                                (rows(1,1,5),rows(1,1,2),8),(rows(1,1,5),rows(1,1,5),4)]:
        assert select_replan({4:left,8:right})['replan_steps_B']==expected


def test_measured_zone_rejects_stationary_reference_and_late_release():
    from tools.charger_funnel_audit import validate_funnel
    rows = [dict(label='expert', motion='funnel_insert', ref_dz=str(h), tight_ticks='0')
            for h in (.043, .04258, .04216, .04174, .00012)]
    rows[-1]['tight_ticks']='10'
    rows.append(dict(label='expert', motion='release', ref_dz='nan', tight_ticks='10'))
    xy = np.zeros(6)
    dz = np.array([44.,41.,39.,38.,.12,.11])
    actions = np.zeros((6,8))
    _, audit = validate_funnel(rows, actions, xy, dz, [])
    assert audit['descending_rows'] == 2
    rows[3]['ref_dz'] = rows[2]['ref_dz']
    with pytest.raises(ValueError, match='velocity'):
        validate_funnel(rows, actions, xy, dz, [])
    rows[4]['tight_ticks']='9'
    with pytest.raises(ValueError, match='ten-frame'):
        validate_funnel(rows, actions, xy, dz, [])
