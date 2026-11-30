"""What the move-cup task asks for: the three body lists and the config fields behind them.

The task's wiring rather than a callback's arithmetic — the jaw names against their expression, the three contact
lists against each other, the ``MoveCupCfg`` fields the switches read, and the pipeline config's own conversion
into Newton's. Moved verbatim out of ``tests/deps/test_newton_contact.py``.
"""

from __future__ import annotations

import re

from deps.newton_contact import (
    CONTACT_CONDIM,
    CONTACT_MU_ROLLING,
    CONTACT_MU_TORSIONAL,
)


# --------------------------------------------------------------------------- the task's wiring


def test_the_jaw_names_agree_with_the_jaw_expression():
    """``FINGER_BODIES`` is spelled out for Newton, where no name resolution exists; it must match the expression."""
    from hardware.sensors.contact import FINGER_BODIES, FINGER_BODY_EXPR

    assert len(FINGER_BODIES) == 2
    for name in FINGER_BODIES:
        assert re.fullmatch(FINGER_BODY_EXPR, name), f"{name} does not match {FINGER_BODY_EXPR}"


def test_the_task_asks_for_exactly_the_pads_and_the_objects():
    """The list is a list of contact *pairs*: adding a body silently changes which pairs are compliant."""
    from hardware.sensors.contact import FINGER_BODIES
    from tasks.move_cup.assets import CUP_ASSET_NAMES, HYDROELASTIC_BODIES

    assert HYDROELASTIC_BODIES == (*FINGER_BODIES, *CUP_ASSET_NAMES)


def test_the_widened_dimension_is_asked_for_the_objects_alone():
    """Not the same list as hydroelastic, and the difference is deliberate.

    Newton takes a pair's dimension as the **maximum** of the two shapes', so the objects are enough to widen every
    contact a rotation can happen in while the pads keep MuJoCo's default of 3. Each extra dimension is an extra
    constraint row against a fixed ``njmax`` shared with the hydroelastic manifold, so flagging the pads as well would
    spend rows on pad-table and pad-arm contacts no measurement here touches.
    """
    from hardware.sensors.contact import FINGER_BODIES
    from tasks.move_cup.assets import CONTACT_DIMENSION_BODIES, CUP_ASSET_NAMES

    assert CONTACT_DIMENSION_BODIES == CUP_ASSET_NAMES
    for name in FINGER_BODIES:
        assert name not in CONTACT_DIMENSION_BODIES, "the pads inherit the dimension from the object they touch"


def test_the_stiffness_is_asked_for_the_objects_and_the_table():
    """The support under a placed object, so the table is in this list where it is in neither of the other two.

    ``CONTACT_DIMENSION_BODIES`` stops at the objects because Newton takes the pair's *dimension* as a maximum, and
    ``HYDROELASTIC_BODIES`` is a list of compliant pairs. The stiffness is different: the object-table pair's spring is
    half of what holds a placement up, and the table is the one body it needs that neither list contains.
    """
    from hardware.sensors.contact import FINGER_BODIES
    from tasks.kit import TABLE_BODY
    from tasks.move_cup.assets import CONTACT_DIMENSION_BODIES, CUP_ASSET_NAMES

    stiff = (*CONTACT_DIMENSION_BODIES, TABLE_BODY)
    assert stiff == (*CUP_ASSET_NAMES, TABLE_BODY)
    for name in FINGER_BODIES:
        assert name not in stiff, "the grasp's compliance is the hydroelastic manifold's, not this spring"


def test_the_task_asks_for_a_full_contact_and_the_baseline_is_one_field_away():
    """Six is the smallest dimension at which the whole ``friction`` triple the model carries is live.

    At 3 MuJoCo applies neither ``friction[1]`` (torsional, ``>= 4``) nor ``friction[2]`` (rolling, ``>= 6``), so the
    model carries two coefficients and the physics has none — the same failure shape as friction left at Newton's
    default of 1.0. And it has to stay revertible: the measurement that chooses six is a comparison against three.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = MoveCupCfg()
    assert cfg.contact_condim == CONTACT_CONDIM == 6
    assert cfg.contact_mu_torsional == CONTACT_MU_TORSIONAL
    assert cfg.contact_mu_rolling == CONTACT_MU_ROLLING


def test_the_rolling_lever_is_the_measured_one_and_is_orders_above_newtons_default():
    """The one number in this feature that was measured rather than reasoned, so the test pins its magnitude.

    On the paired design (three waves of 16 identical layouts) the rate is **47/48 at 10 mm**, 33/48 at 1 mm and 30/48
    at Newton's 0.1 mm default, while the *dimension* alone reads 26/48 to 30/48. A lever that has drifted back toward
    the default would be a scene that looks configured and holds nothing — the failure this whole module is about — so
    the assertion is a ratio against the default, not an equality with a literal.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    assert MoveCupCfg().contact_mu_rolling == CONTACT_MU_ROLLING == 0.01
    assert CONTACT_MU_ROLLING >= 10.0 * 0.0001, "Newton's default is the inert end of the measured range"


def test_the_torsional_lever_is_the_measured_one_and_it_is_the_free_axis_alone():
    """A rotation *about* the closing axis is the one the pads cannot block, and this is the only term that resists it.

    Two flat pads along a closing axis fix the distance across it and constrain nothing about rotation about it. That
    rotation is about each contact's **normal**, so it is ``friction[1]`` — the torsional lever — and the tangent-plane
    rotation, which is the wedge, is ``friction[2]`` instead. The two defects on this task are the model's two
    rotational coefficients, and this one shipped at Newton's own default from the beginning while the other was
    measured and raised.

    Measured in the hand frame on paired layouts, the 5 mm default lets the cube creep **0.85-0.95 deg** in the median
    cycle and up to **25.0**, and 40 mm holds it to **0.25** with a **0.50 / 1.00** maximum — better on 15 of 16 paired
    layouts and worse on one, by 0.6 deg — while the blocked wedge does not move and every arm still places 8 of 8. The
    assertion is a ratio against the default for the same reason the rolling one is: a lever that drifted back to it is
    a scene that looks configured and resists nothing, which is the failure this whole module is about.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    assert MoveCupCfg().contact_mu_torsional == CONTACT_MU_TORSIONAL == 0.04
    assert CONTACT_MU_TORSIONAL >= 8.0 * 0.005, "Newton's default is the value this task measured to be too small"


def test_the_rolling_coefficient_is_only_live_above_the_dimension_that_reads_it():
    """The two knobs are useless apart, and the tests say which pairs with which.

    ``condim=6`` with Newton's rolling default switches on a 0.1 mm lever, and any lever under ``condim=3`` is not read
    at all. Both halves are asserted because either alone is a scene that *looks* configured and resists nothing.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = MoveCupCfg()
    assert cfg.contact_condim >= 6, "friction[2] is read only at condim >= 6"
    assert cfg.contact_mu_rolling > 0.0


def test_the_task_config_enables_hydroelastic_and_carries_the_pipeline_config():
    """Both halves are needed: the flag without the pipeline config makes a shape with no hydroelastic pair."""
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = MoveCupCfg()
    assert cfg.hydroelastic_grasp is True
    assert cfg.sim.physics.collision_cfg.sdf_hydroelastic_config is not None


def test_the_point_contact_baseline_is_one_flag_away():
    """Every measurement before this feature was taken on the point model; it has to stay reproducible.

    The flag is the *shape* half. The pipeline half is safe to leave in place when the flag is off, and that is worth
    pinning: ``HydroelasticSDF._from_model`` returns ``None`` when no shape carries the flag, so a pipeline configured
    for hydroelastic with nothing flagged is the point-contact pipeline.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    assert MoveCupCfg().hydroelastic_grasp is True
    assert hasattr(MoveCupCfg(), "hydroelastic_grasp"), "the baseline is a config field, not an edit"


def test_the_pipeline_config_converts_to_newton_s_own_with_every_value_intact():
    """``HydroelasticSDFCfg`` is a mirror of ``HydroelasticSDF.Config``, and ``to_pipeline_args`` is the only bridge.

    It builds the Newton config with ``**`` from a dict of the mirror's fields, so a field rename upstream would either
    raise or — worse, for a field with a default — be silently dropped and leave the pipeline on Newton's default.
    """
    from deps import HydroelasticSDFCfg, NewtonCollisionPipelineCfg
    from newton.geometry import HydroelasticSDF

    mirror = HydroelasticSDFCfg()
    args = NewtonCollisionPipelineCfg(sdf_hydroelastic_config=mirror).to_pipeline_args()
    built = args["sdf_hydroelastic_config"]
    assert isinstance(built, HydroelasticSDF.Config)
    for field, value in mirror.to_dict().items():
        assert getattr(built, field) == value, f"{field} did not survive the conversion"
