"""Explicit compatibility shim for the former import path."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.backends.newton_contact_stiffness")
