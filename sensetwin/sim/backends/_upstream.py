"""Compatibility shim for the former backend-owned upstream resolver."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.upstream")
