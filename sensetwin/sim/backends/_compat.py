"""Compatibility shim for the former backend-owned stack repair."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.stack_compat")
