"""Compatibility shim for the former backend-owned model converter."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.install.models")
