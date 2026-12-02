"""Compatibility shim for visualizer configuration owned by simulation."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.visualizers")
