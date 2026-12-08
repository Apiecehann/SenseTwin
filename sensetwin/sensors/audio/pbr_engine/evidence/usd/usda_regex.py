"""Regular expressions for USD ASCII parsing."""
from __future__ import annotations

import re


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

_NUMBER_RE = re.compile(_NUMBER)

_USDA_LIT_OR_COMMENT = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|@[^@\n]*@|#[^\n]*'
)

_NON_NL = re.compile(r'[^\n]')

_PRIM_DECL = re.compile(r'\b(?:def|over)\s+(?:(\w+)\s+)?"([^"]+)"')

_VSET_DECL = re.compile(r'\bvariantSet\s+"([^"]+)"\s*=')

_BLOCK_TOK = re.compile(r'\(|\[|\b(?:def|over|variantSet)\b')

_DELIM_RE = {
    '{': re.compile(r'[{}]'),
    '(': re.compile(r'[()]'),
    '[': re.compile(r'[\[\]]'),
}

_NUM_TRANS = str.maketrans('(),[]\n\r\t', '        ')

_BAD_NUM_SEQ = re.compile(
    r'[^0-9eE.+\-\s]|(?:\.\d*\.)|(?<![\d])\.(?!\d)|(?<![\d.])[eE]|(?:[eE](?![+-]?\d))|(?:[eE][+-]?\d+[eE])|(?:[+-](?![.\d]))|(?:(?<=[\d.])[+-])'
)

_OP_NAME_RE = re.compile(r'\w+(?::\w+)*')
