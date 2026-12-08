"""Material name resolution from scene documents."""
from __future__ import annotations

import json
import re
from ..material.si.catalog import resolve_si_material
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=128)
def _json_document_bytes(raw: bytes):
    return json.loads(raw)

def config_document(path):
    return _json_document_bytes(Path(path).read_bytes())

_DESCRIPTIVE_ALIASES = {
    'wooden': 'wood',
    'oak': 'hardwood',
    'polymer': 'rigid_chute',
    'stainless': 'stainless_steel',
    'granite': 'mineral_stone',
    'metallic': 'metal',
    'brass': 'brass_mortise_lock',
    'woven': 'fabric',
    'sponge': 'open_cell_foam',
}

def material_name(text):
    """Resolve exact SI identifiers first, then unambiguous descriptive tokens."""
    raw = str(text or '').strip()
    if not raw:
        return None
    # 1. Try normalized whole identifier directly (preserves wood_hard_1, metal_1, soft_foam, etc.).
    norm = re.sub(r'[\s-]+', '_', raw.lower())
    try:
        return resolve_si_material(_DESCRIPTIVE_ALIASES.get(norm, norm)).name
    except KeyError:
        pass
    # 2. Try identifier tokens preserving underscores/digits (e.g., inside paths or tags).
    id_tokens = re.findall(r'[a-z][a-z0-9]*(?:_[a-z0-9]+)*', raw.lower())
    found = set()
    for tok in id_tokens:
        try:
            found.add(resolve_si_material(_DESCRIPTIVE_ALIASES.get(tok, tok)).name)
        except KeyError:
            continue
    if 'stainless_steel' in found:
        found.discard('steel')
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return None
    # 3. Try camelCase / alpha descriptive tokens (e.g., Wood001, Metal027, "Stainless Steel").
    words = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', raw)
    alpha_tokens = re.findall(r'[a-z]+', words.lower())
    # Also test adjacent 2-word and 3-word compound phrases (e.g. "soft foam", "open cell foam").
    for span in (3, 2):
        for idx in range(len(alpha_tokens) - span + 1):
            phrase = '_'.join(alpha_tokens[idx:idx + span])
            try:
                found.add(resolve_si_material(phrase).name)
            except KeyError:
                continue
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return None
    for token in alpha_tokens:
        try:
            found.add(resolve_si_material(_DESCRIPTIVE_ALIASES.get(token, token)).name)
        except KeyError:
            continue
    if 'stainless_steel' in found:
        found.discard('steel')
    return found.pop() if len(found) == 1 else None

def tabletop_material_name(text):
    return material_name(text) or "hardwood"
