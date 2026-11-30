"""Prevent table sliding during grip formation and lift (tasks §52.3)."""
from types import SimpleNamespace
import torch
from control.charger_insertion import ChargerPickup, straight_reference


def test_close_does_not_chase_an_adapter_pushed_by_one_jaw():
    controller=ChargerPickup()
    anchor=torch.tensor([[.43,-.17,.0935]])
    controller._phase_goal=anchor.clone()
    controller._target_for=lambda phase,env: anchor+torch.tensor([[0.,-.025,0.]])
    observed=controller._reaim_in_plane(SimpleNamespace(name='close'),None)
    torch.testing.assert_close(observed,anchor)


def test_close_cannot_start_from_an_off_centre_descent_even_after_timeout():
    controller=ChargerPickup()
    phase=next(p for p in controller.phases if p.name=='descend')
    controller._phase_index=1
    controller._phase_steps=1000
    controller._phase_budget=1
    controller._phase_goal=torch.tensor([[.43,-.17,.0935]])
    controller.last_approach_error=0.;controller.last_closing_error=0.
    for _ in range(20):
        controller._advance_if_done(phase,controller._phase_goal+torch.tensor([[.001,0.,0.]]))
    assert controller.phase=='descend'
    for _ in range(10):
        controller._advance_if_done(phase,controller._phase_goal)
    assert controller.phase=='close'


def test_lift_stays_on_its_vertical_line_and_waits_for_side_error():
    start=torch.tensor([[.43,-.17,.05]])
    end=torch.tensor([[.43,-.17,.11]])
    measured=start+torch.tensor([[.005,0.,.02]])
    reference,progress,_=straight_reference(start,end,measured,.02)
    assert progress==.02
    torch.testing.assert_close(reference[:,:2],start[:,:2])
    reference,progress,_=straight_reference(start,end,reference,progress)
    assert progress==.021
    torch.testing.assert_close(reference[:,:2],start[:,:2])
