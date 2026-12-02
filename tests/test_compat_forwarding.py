"""Forwarding helpers preserve identities across split canonical modules."""

from __future__ import annotations

from types import ModuleType

import sensetwin.compat as compat


def test_forward_split_resolves_named_owner_lazily(monkeypatch) -> None:
    """Each split name resolves to the object on its canonical module."""
    imported: list[str] = []
    content = ModuleType("content")
    refinement = ModuleType("refinement")

    def first() -> str:
        return "first"

    def second() -> str:
        return "second"

    content.first = first
    content.__all__ = ("first",)
    refinement.second = second
    modules = {"content": content, "refinement": refinement}

    def fake_import(name: str) -> ModuleType:
        imported.append(name)
        return modules[name]

    monkeypatch.setattr(compat, "import_module", fake_import)
    scope: dict[str, object] = {}
    canonical = compat.forward_split(
        scope,
        "content",
        {"second": "refinement"},
    )

    assert canonical is content
    assert imported == ["content"]
    assert scope["__all__"] == ("first", "second")
    assert scope["__getattr__"]("second") is second
    assert imported == ["content", "refinement"]
