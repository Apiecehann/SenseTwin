"""Explicit compatibility shim split across content and task scene modules."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.content.stage_tap")


def light_workpiece(*args, **kwargs):
    from sensetwin.envs.scenes.lighting import light_workpiece as target

    return target(*args, **kwargs)
