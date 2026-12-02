"""Compatibility facade for the former environment runner package."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.runtime.runner")
