"""Additional solved contact measures in archive column order."""

WORK = ("rolling_work_j", "spin_work_j")
SPEED = ("slip_speed_m_s", "rolling_speed_rad_s", "spin_speed_rad_s")
FIELDS = WORK + SPEED
MEASURE_UNITS = dict(zip(FIELDS, ("J", "J", "m/s", "rad/s", "rad/s")))


def measures(summary):
    return {name: getattr(summary, name) for name in FIELDS}


def merge_measures(first, second):
    return {name: _merge(name, first, second) for name in FIELDS}


def _merge(name, first, second):
    a, b = getattr(first, name), getattr(second, name)
    return _combine(name, a, b, first.normal_impulse_ns,
                    second.normal_impulse_ns)


def _combine(name, a, b, impulse_a, impulse_b):
    if name in WORK:
        return a + b
    total = impulse_a + impulse_b
    if not total:
        return 0.0
    return (a * impulse_a + b * impulse_b) / total


def run_measures(summary, selected):
    return measures(summary) if selected else dict.fromkeys(FIELDS, 0.0)
