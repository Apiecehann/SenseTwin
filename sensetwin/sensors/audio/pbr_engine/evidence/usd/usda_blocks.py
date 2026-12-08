"""USD block tree and variant set parsing."""
from __future__ import annotations

import re

from .usda_regex import _BLOCK_TOK, _DELIM_RE, _PRIM_DECL, _VSET_DECL
from .usda_text import _is_ident_char, _mask_usda


def _find_bracket_span(masked: str, key: str) -> tuple[int, int] | None:
    """Return the inner span of `<key> = [...]` in masked USDA text."""
    n = len(masked)
    klen = len(key)
    pos = 0
    while True:
        idx = masked.find(key, pos)
        if idx == -1:
            return None
        pos = idx + klen
        if idx > 0:
            prev = masked[idx - 1]
            if _is_ident_char(prev) or prev == ':':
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


class _UsdaTreeParser:
    """Single-pass prim parser over masked USDA text."""

    def __init__(self, text: str, masked: str) -> None:
        self.text = text
        self.masked = masked
        self.n = len(masked)
        self.nodes: list[dict] = []

    def parse(self) -> list[dict]:
        self._parse_block(0, self.n, None, {})
        return self.nodes

    def _match_delim(self, i: int, open_ch: str) -> int:
        pat = _DELIM_RE[open_ch]
        depth = 0
        pos = i
        while pos < self.n:
            m = pat.search(self.masked, pos)
            if not m:
                return self.n - 1
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return m.start()
            pos = m.end()
        return self.n - 1

    def _skip_ws(self, i: int) -> int:
        while i < self.n and self.masked[i].isspace():
            i += 1
        return i

    def _parse_block(self, start, end, parent, active_variants):
        i = start
        own_parts: list[tuple[str, str]] = []
        chunk_start = start
        while i < end:
            m_tok = _BLOCK_TOK.search(self.masked, i, end)
            if not m_tok:
                break
            i = m_tok.start()
            tok = m_tok.group(0)
            if tok in ('[', '('):
                i = self._match_delim(i, tok) + 1
                continue
            if tok in ('def', 'over'):
                consumed = self._parse_prim(
                    i,
                    start,
                    end,
                    parent,
                    active_variants,
                    own_parts,
                    chunk_start,
                )
                if consumed is not None:
                    i, chunk_start = consumed
                    continue
            elif tok == 'variantSet':
                consumed = self._parse_variant_set(
                    i,
                    start,
                    end,
                    parent,
                    active_variants,
                    own_parts,
                    chunk_start,
                )
                if consumed is not None:
                    i, chunk_start = consumed
                    continue
            i = m_tok.end()
        part = (self.text[chunk_start:end], self.masked[chunk_start:end])
        own_parts.append(part)
        return own_parts

    def _parse_prim(
        self,
        i,
        start,
        end,
        parent,
        active_variants,
        own_parts,
        chunk_start,
    ):
        masked = self.masked
        m_prim = _PRIM_DECL.match(self.text, i)
        if not m_prim or (i != start and _is_ident_char(masked[i - 1])):
            return None
        kind = m_prim[1] or ''
        name = m_prim[2]
        pos = self._skip_ws(m_prim.end())
        header = ''
        header_masked = ''
        if pos < end and masked[pos] == '(':
            h_end = self._match_delim(pos, '(')
            header = self.text[pos + 1:h_end]
            header_masked = masked[pos + 1:h_end]
            pos = self._skip_ws(h_end + 1)
        own_parts.append(
            (self.text[chunk_start:i], masked[chunk_start:i])
        )
        if pos >= end or masked[pos] != '{':
            return None
        b_end = self._match_delim(pos, '{')
        pattern = r'\bactive\s*=\s*(?:false|0)\b'
        inactive = re.search(pattern, header_masked, re.I)
        if not inactive:
            node = {
                'kind': kind,
                'name': name,
                'parent': parent,
                'header': header,
                'parts': [],
                'masked_parts': [],
            }
            self.nodes.append(node)
            own_variants = _parse_variant_selections(header)
            sub_parts = self._parse_block(
                pos + 1,
                b_end,
                node,
                own_variants,
            )
            node['parts'] = [p[0] for p in sub_parts]
            node['masked_parts'] = [p[1] for p in sub_parts]
        return b_end + 1, b_end + 1

    def _parse_variant_set(
        self,
        i,
        start,
        end,
        parent,
        active_variants,
        own_parts,
        chunk_start,
    ):
        masked = self.masked
        m_vset = _VSET_DECL.match(self.text, i)
        if not m_vset or (i != start and _is_ident_char(masked[i - 1])):
            return None
        pos = self._skip_ws(m_vset.end())
        own_parts.append(
            (self.text[chunk_start:i], masked[chunk_start:i])
        )
        if pos >= end or masked[pos] != '{':
            return None
        vs_end = self._match_delim(pos, '{')
        selected = active_variants.get(m_vset[1])
        vi = pos + 1
        while vi < vs_end:
            vi = self._parse_variant(
                vi,
                vs_end,
                parent,
                active_variants,
                selected,
                own_parts,
            )
        return vs_end + 1, vs_end + 1

    def _parse_variant(
        self,
        vi,
        vs_end,
        parent,
        active_variants,
        selected,
        own_parts,
    ):
        text = self.text
        masked = self.masked
        while vi < vs_end and text[vi].isspace():
            vi += 1
        if vi >= vs_end or text[vi] != '"':
            return vi + 1
        m_vn = re.match(r'"((?:\\.|[^"\\])*)"', text[vi:vs_end])
        if not m_vn:
            return vi + 1
        vname = m_vn.group(1)
        vp = self._skip_ws(vi + m_vn.end())
        if vp < vs_end and masked[vp] == '(':
            vp = self._skip_ws(self._match_delim(vp, '(') + 1)
        if vp < vs_end and masked[vp] == '{':
            vb_end = self._match_delim(vp, '{')
            if selected is not None and vname == selected:
                own_parts.extend(
                    self._parse_block(vp + 1, vb_end, parent, active_variants)
                )
            return vb_end + 1
        return vi + 1


def _parse_usda_tree(
    text: str,
    _clean: bool = False,
    _masked: str | None = None,
) -> list[dict]:
    """Parse USDA prim hierarchy over one quote/asset/comment-masked scanner."""
    masked = _masked if _masked is not None else _mask_usda(text)
    return _UsdaTreeParser(text, masked).parse()
