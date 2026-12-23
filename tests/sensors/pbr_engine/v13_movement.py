"""Measured spectrum changes relative to the point-recoil baseline."""
from debt_metrics import assert_movement

MOVED = {
    "box_center": {
        "old": (0.11998862028121948, 0.005233750442037675,
                649.4851134722454),
        "new": (0.005237995181232691, 0.0002178580973490013,
                762.9425343263209),
        "max_abs_diff": 0.11998974194807488,
        "reason": (
            "The Hertz cell excites short panel waves at the "
            "antinode. Their reciprocal mobility lowers compression "
            "impulse."
        ),
    },
    "box_edge": {
        "old": (0.01453703548759222, 0.000652079991238732,
                609.7254278835271),
        "new": (0.003515502903610468, 0.00015611991039325086,
                677.6794806405372),
        "max_abs_diff": 0.015053786104544997,
        "reason": (
            "The restrained rim suppresses the contact cell "
            "mobility. Recoil reduces the impulse less than at the "
            "centre."
        ),
    },
    "cup": {
        "old": (0.2975592315196991, 0.014594975126858725,
                4304.981965423254),
        "new": (0.18678712844848633, 0.00903095273576231,
                4282.598770048175),
        "max_abs_diff": 0.3088650777935982,
        "reason": (
            "Additional wall and floor orders contribute to rim "
            "recoil even when the pressure aperture rejects their "
            "oscillation."
        ),
    },
    "guide": {
        "old": (0.10146822780370712, 0.006271950425169332,
                1068.3792746005001),
        "new": (0.0460130013525486, 0.0016970863055777022,
                2107.9377743072355),
        "max_abs_diff": 0.10146873884281149,
        "reason": (
            "The enriched slab and rail modes change driving-point "
            "inertia and the held-force transfer."
        ),
    },
    "mat": {
        "old": (0.07363194227218628, 0.004816172630165346,
                206.31763940666337),
        "new": (0.06849143654108047, 0.004548223657474191,
                205.89102693790133),
        "max_abs_diff": 0.0990399606525898,
        "reason": (
            "Refined compression modes redistribute the mat "
            "response relative to the vent pressure."
        ),
    },
    "nest": {
        "old": (0.44326314330101013, 0.040965481364527066,
                6901.817907877231),
        "new": (0.7542136311531067, 0.05065908425235084,
                13187.222373782859),
        "max_abs_diff": 1.1114881932735443,
        "reason": (
            "Opposed shell bending lengthens the pulse. Newly "
            "resolved lobes near 13 and 17 kHz dominate its "
            "radiation."
        ),
    },
    "slide_hit": {
        "old": (0.08228089660406113, 0.0019516137386754132,
                974.6887402594152),
        "new": (0.09138660877943039, 0.001818010844371592,
                1046.5388999164447),
        "max_abs_diff": 0.09946594946086407,
        "reason": (
            "The collision adds the refined block and table "
            "radiation to the updated sliding background."
        ),
    },
    "slide_miss": {
        "old": (0.014144199900329113, 0.0015604575748621714,
                705.1836472826631),
        "new": (0.01404586061835289, 0.0015434845255011822,
                698.2240699796533),
        "max_abs_diff": 0.00030705053359270096,
        "reason": (
            "The slide projects sustained work onto the refined "
            "receiver modes without a discrete impulse."
        ),
    },
    "tape": {
        "old": (0.06161491945385933, 0.009129023027814119,
                2085.5903387492885),
        "new": (0.04237585514783859, 0.005910598472947687,
                2406.721327118463),
        "max_abs_diff": 0.03469656594097614,
        "reason": (
            "The guided strip and wooden receiver use the refined "
            "sliding banks with a finite panel footprint."
        ),
    },
    "wood_light": {
        "old": (0.09096608310937881, 0.0038362258213035087,
                1760.7149758159762),
        "new": (0.052555911242961884, 0.0015352832852353288,
                1180.0076431339112),
        "max_abs_diff": 0.10212955623865128,
        "reason": (
            "The weak block strike drives the refined wood and "
            "support modes with a relatively long force pulse."
        ),
    },
    "wood_strong": {
        "old": (0.9024208784103394, 0.025258392252721938,
                1990.3025035467908),
        "new": (0.8359968066215515, 0.014435261313800421,
                2389.3176210278666),
        "max_abs_diff": 0.9024181226793644,
        "reason": (
            "The shorter strong strike excites more upper modes of "
            "the same wood and support structure."
        ),
    },
}


def assert_record(name: str, pcm, old_pcm) -> None:
    assert_movement(MOVED[name], pcm, old_pcm)
