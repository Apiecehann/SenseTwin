"""Translate role-qualified release descriptions into optional source material priors."""
import re
from ..evidence_geometry import material_name
from ..si_materials import resolve_si_material


_CLAUSE_BREAK = re.compile(r"\b(?:and|or|with|on|in|into|onto|from|to|of|a|an|the|by|over|under|against)\b", re.I)
_ROLE_NOUNS_ALL = re.compile(
    r"\b(?:cup|jug|pitcher|spatula|spoon|turner|dish|block|slider|stylus|sphere|ball|nail|"
    r"plate|panel|board|ramp|rails?|bowl|basin|receiver|target)\b",
    re.I,
)


def _resolve_solid_phrase(phrase: str):
    """Resolve the longest valid non-liquid material suffix after any conjunction or prior role noun."""
    seg = _CLAUSE_BREAK.split(phrase)[-1]
    seg = _ROLE_NOUNS_ALL.split(seg)[-1]
    tokens = [tok for tok in re.split(r"\s+", seg.strip()) if tok]
    for start in range(len(tokens)):
        cand = " ".join(tokens[start:])
        name = material_name(cand)
        if name and not resolve_si_material(name).is_liquid:
            return name
    return None


def material_hints(description):
    hints = {}
    target_spans = []
    target_re = re.compile(
        r"\b(?:strikes?|hits?|collides?\s+with)\s+(?:a\s+|an\s+|the\s+)?"
        r"([a-z0-9_]+(?:[- ][a-z0-9_]+){0,2})\s+(?:block|target)\b",
        re.I,
    )
    target = target_re.search(description)
    if target:
        t_name = _resolve_solid_phrase(target[1])
        if t_name:
            hints["target"] = t_name
            target_spans.append(target.span())

    def _in_target(span):
        return any(span[0] < ts[1] and span[1] > ts[0] for ts in target_spans)

    for role, nouns in (
        ("source", "cup|jug|pitcher|spatula|spoon|turner|dish|block|slider|stylus|sphere|ball|nail"),
        ("receiver", "plate|panel|board|ramp|rails?|bowl|basin|receiver"),
    ):
        pattern = re.compile(r"\b([a-z0-9_]+(?:[- ][a-z0-9_]+){0,2})\s+(?:" + nouns + r")\b", re.I)
        for match in pattern.finditer(description):
            if role == "source" and _in_target(match.span()):
                continue
            name = _resolve_solid_phrase(match[1])
            if name:
                hints[role] = name
                break

    liquid = re.findall(r"\b(milk|oil|coffee|water)\b", description, re.I)
    if len(set(word.lower() for word in liquid)) == 1:
        hints["liquid"] = material_name(liquid[0])
        # Physical objects carried by the source. Some solver overlays describe
        # the kinematic solid only as a generic box and omit its orientation.
        tool = re.search(r"\b(spoon|spatula|turner|dish|egg)\b", description, re.I)
        if tool:
            hints["immersed_body"] = tool[1].lower()
            if hints["immersed_body"] == "egg":
                hints["source"] = "eggshell"
        if re.search(r"\bcup\b", description, re.I):
            hints["cup_receiver"] = bool(re.search(r"\b(receiver|bowl|basin)\b", description, re.I))
        if re.search(r"\bfunnel\b", description, re.I):
            hints["funnel"] = True
    return hints
