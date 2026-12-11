"""Group timeline payloads stay passive and core stays physics-independent."""
from __future__ import annotations

import subprocess
import sys

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)


def test_group_timeline_fields_default_to_empty_tuples():
    observation = CausalSceneObservation("impact", 1.0, 48000, 1)
    assert observation.group_objects == ()
    assert observation.group_holds == ()
    assert observation.group_loads == ()
    assert observation.group_preloads == ()


def test_group_timeline_fields_retain_arbitrary_objects():
    objects = (object(), object())
    holds = (object(),)
    loads = (object(), object(), object())
    preloads = (object(),)
    observation = CausalSceneObservation(
        "impact", 1.0, 48000, 1,
        group_objects=objects, group_holds=holds, group_loads=loads,
        group_preloads=preloads,
    )
    assert observation.group_objects is objects
    assert observation.group_holds is holds
    assert observation.group_loads is loads
    assert observation.group_preloads is preloads


def test_importing_core_observation_does_not_import_physics():
    code = (
        "import sys\n"
        "import sensetwin.sensors.audio.pbr_engine.core.observation\n"
        "bad = [name for name in sys.modules "
        "if name.startswith('sensetwin.sensors.audio.pbr_engine.physics')]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
