"""Explicit compatibility shim for the former import path."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.sensors.tactile.backends.newton_audio_soft")
