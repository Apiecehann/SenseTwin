"""Compatibility facade for the former simulation dependency package."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sim.backends")
