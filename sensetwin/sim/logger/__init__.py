"""Compatibility facade for the former simulation logger package."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.runtime.runlog")
