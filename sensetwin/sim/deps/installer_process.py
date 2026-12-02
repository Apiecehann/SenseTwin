"""Explicit compatibility shim for the former import path."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.install.installer_process")
