"""USD block tree and variant set parsing."""
from __future__ import annotations

import re

from .usda_regex import _BLOCK_TOK, _DELIM_RE, _PRIM_DECL, _VSET_DECL
from .usda_text import _is_ident_char, _mask_usda


def _find_bracket_span(masked: str, key: str) -> tuple[int, int] | None:
    """Locate `<key> = [...]` in masked USDA text and return (inner_start, inner_end)."""
    n = len(masked)
    klen = len(key)
    pos = 0
    while True:
        idx = masked.find(key, pos)
        if idx == -1:
            return None
        pos = idx + klen
        if idx > 0 and (_is_ident_char(masked[idx - 1]) or masked[idx - 1] == ':'):
            continue
        if pos < n and (_is_ident_char(masked[pos]) or masked[pos] == ':'):
            continue
        j = pos
        while j < n and masked[j].isspace():
            j += 1
        if j >= n or masked[j] != '=':
            continue
        j += 1
        while j < n and masked[j].isspace():
            j += 1
        if j >= n or masked[j] != '[':
            continue
        end = masked.find(']', j + 1)
        if end == -1:
            return None
        return j + 1, end

def _parse_variant_selections(header: str) -> dict[str, str]:
    selections: dict[str, str] = {}
    m = re.search(r'\bvariants\s*=\s*\{([^{}]*)\}', header)
    if not m:
        return selections
    for vm in re.finditer(r'\bstring\s+(\w+)\s*=\s*"([^"]+)"', m[1]):
        selections[vm[1]] = vm[2]
    return selections

def _parse_usda_tree(text: str, _clean: bool = False, _masked: str | None = None) -> list[dict]:
    """Parse USDA prim hierarchy at C-regex speed using a single quote/asset/comment-masked scanner."""
    masked = _masked if _masked is not None else _mask_usda(text)
    n = len(masked)
    nodes: list[dict] = []

    def _match_delim(i: int, open_ch: str, close_ch: str) -> int:
        pat = _DELIM_RE[open_ch]
        depth = 0
        pos = i
        while pos < n:
            m = pat.search(masked, pos)
            if not m:
                return n - 1
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return m.start()
            pos = m.end()
        return n - 1

    def _skip_ws(i: int) -> int:
        while i < n and masked[i].isspace():
            i += 1
        return i

    def _parse_block(start: int, end: int, parent: dict | None, active_variants: dict[str, str]):
        i = start
        own_parts: list[tuple[str, str]] = []
        chunk_start = start
        while i < end:
            m_tok = _BLOCK_TOK.search(masked, i, end)
            if not m_tok:
                break
            i = m_tok.start()
            tok = m_tok.group(0)
            if tok == '[':
                i = _match_delim(i, '[', ']') + 1
                continue
            if tok == '(':
                i = _match_delim(i, '(', ')') + 1
                continue
            if tok in ('def', 'over'):
                m_prim = _PRIM_DECL.match(text, i)
                if m_prim and (i == start or not _is_ident_char(masked[i - 1])):
                    own_parts.append((text[chunk_start:i], masked[chunk_start:i]))
                    kind = m_prim[1] or ''
                    name = m_prim[2]
                    pos = _skip_ws(m_prim.end())
                    header = ''
                    header_masked = ''
                    if pos < end and masked[pos] == '(':
                        h_end = _match_delim(pos, '(', ')')
                        header = text[pos + 1:h_end]
                        header_masked = masked[pos + 1:h_end]
                        pos = _skip_ws(h_end + 1)
                    if pos < end and masked[pos] == '{':
                        b_end = _match_delim(pos, '{', '}')
                        # Evaluate `active = false` on masked header so string docs cannot spoof it!
                        is_inactive = bool(re.search(r'\bactive\s*=\s*(?:false|0)\b', header_masked, re.I))
                        if not is_inactive:
                            own_variants = _parse_variant_selections(header)
                            node = {
                                'kind': kind,
                                'name': name,
                                'parent': parent,
                                'header': header,
                                'parts': [],
                                'masked_parts': [],
                            }
                            nodes.append(node)
                            sub_parts = _parse_block(pos + 1, b_end, node, own_variants)
                            node['parts'] = [p[0] for p in sub_parts]
                            node['masked_parts'] = [p[1] for p in sub_parts]
                        i = b_end + 1
                        chunk_start = i
                        continue
            elif tok == 'variantSet':
                m_vset = _VSET_DECL.match(text, i)
                if m_vset and (i == start or not _is_ident_char(masked[i - 1])):
                    own_parts.append((text[chunk_start:i], masked[chunk_start:i]))
                    vset_name = m_vset[1]
                    pos = _skip_ws(m_vset.end())
                    if pos < end and masked[pos] == '{':
                        vs_end = _match_delim(pos, '{', '}')
                        selected = active_variants.get(vset_name)
                        vi = pos + 1
                        while vi < vs_end:
                            while vi < vs_end and text[vi].isspace():
                                vi += 1
                            if vi < vs_end and text[vi] == '"':
                                m_vn = re.match(r'"((?:\\.|[^"\\])*)"', text[vi:vs_end])
                                if m_vn:
                                    vname = m_vn.group(1)
                                    vp = _skip_ws(vi + m_vn.end())
                                    if vp < vs_end and masked[vp] == '(':
                                        vp = _skip_ws(_match_delim(vp, '(', ')') + 1)
                                    if vp < vs_end and masked[vp] == '{':
                                        vb_end = _match_delim(vp, '{', '}')
                                        if selected is not None and vname == selected:
                                            own_parts.extend(_parse_block(vp + 1, vb_end, parent, active_variants))
                                        vi = vb_end + 1
                                        continue
                            vi += 1
                        i = vs_end + 1
                        chunk_start = i
                        continue
            i = m_tok.end()
        own_parts.append((text[chunk_start:end], masked[chunk_start:end]))
        return own_parts

    _parse_block(0, n, None, {})
    return nodes
