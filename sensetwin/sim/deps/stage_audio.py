"""Explicit compatibility shim split across content and task scene modules."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.content.stage_audio")


def refine_workpiece(*args, **kwargs):
    from sensetwin.envs.scenes.refinement import refine_workpiece as target

    return target(*args, **kwargs)
