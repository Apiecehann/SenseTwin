"""Explicit single-case arm pilots. The current task defaults remain unchanged."""

from importlib import import_module

TOOLS = {"O02": "dimm", "T02": "pdu"}
PILOTS = {code: "fr3-" + tool for code, tool in TOOLS.items()}


def protocol(code, pilot):
    if code not in PILOTS or PILOTS[code] != pilot:
        raise ValueError("Unknown whole-arm pilot")
    return import_module(f".{TOOLS[code]}_data", __package__)
