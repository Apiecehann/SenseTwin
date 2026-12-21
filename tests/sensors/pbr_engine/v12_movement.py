"""Measured playback changes from reciprocal point recoil."""
from debt_metrics import assert_movement

MOVED = {
    "box_center": {
        "old": (0.07600589841604233, 0.0031700248905730823,
                562.5104878262466),
        "new": (0.11998862028121948, 0.005233750442037675,
                649.4851134722454),
        "max_abs_diff": 0.09808288514614105,
        "reason": "the lid centre moves strongly, reducing pulse inertia "
                  "while retaining the full modal pickup",
    },
    "box_edge": {
        "old": (0.01503234077244997, 0.000671443675956584,
                605.7131933963038),
        "new": (0.01453703548759222, 0.000652079991238732,
                609.7254278835271),
        "max_abs_diff": 0.0007645264267921448,
        "reason": "lower mobility near the rim produces a smaller "
                  "correction to the generated pulse",
    },
    "cup": {
        "old": (0.38739803433418274, 0.01900731662211873,
                4302.79839153407),
        "new": (0.2975592315196991, 0.014594975126858725,
                4304.981965423254),
        "max_abs_diff": 0.08983880281448364,
        "reason": "rim and floor strikes have distinct recoil masses "
                  "while local shell flexure sets contact duration",
    },
    "guide": {
        "old": (0.13653577864170074, 0.008619679984144707,
                301.2155654569563),
        "new": (0.10146822780370712, 0.006271950425169332,
                1068.3792746005001),
        "max_abs_diff": 0.18684282898902893,
        "reason": "slab recoil shortens the punch pulse and excites "
                  "higher modes without counting slab compliance twice",
    },
    "nest": {
        "old": (0.480673223733902, 0.043416315454083296,
                6800.304835882611),
        "new": (0.44326314330101013, 0.040965481364527066,
                6901.817907877231),
        "max_abs_diff": 0.3521033525466919,
        "reason": "the generated contact uses both shells' point mobility "
                  "and keeps the physical pickups",
    },
}


def assert_record(name: str, pcm, old_pcm) -> None:
    assert_movement(MOVED[name], pcm, old_pcm)
