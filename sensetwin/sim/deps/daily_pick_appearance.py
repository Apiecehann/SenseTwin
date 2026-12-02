"""Explicit compatibility shim for the former import path."""

from sensetwin.compat import forward

forward(globals(), "sensetwin.content.daily_pick_appearance")
