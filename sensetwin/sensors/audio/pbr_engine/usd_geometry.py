"""Compatibility facade for the USD geometry package."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation

from .evidence.usd.usda_regex import (
    _NUMBER,
    _NUMBER_RE,
    _USDA_LIT_OR_COMMENT,
    _NON_NL,
    _PRIM_DECL,
    _VSET_DECL,
    _BLOCK_TOK,
    _DELIM_RE,
    _NUM_TRANS,
    _BAD_NUM_SEQ,
    _OP_NAME_RE,
)
from .evidence.usd.usda_text import _mask_usda, numbers, _is_ident_char, attr
from .evidence.usd.usda_blocks import (
    _find_bracket_span,
    _parse_variant_selections,
    _parse_usda_tree,
)
from .evidence.usd.usda_xform import (
    _extract_xform_ops,
    _transform,
    _read_axis_token,
)
from .evidence.usd.usda_bounds import (
    _points,
    _primitive_world_bounds,
    component_geometry,
)
from .evidence.usd.usda_read import read_asset, _read

__all__ = [
    "_NUMBER",
    "_NUMBER_RE",
    "_USDA_LIT_OR_COMMENT",
    "_NON_NL",
    "_PRIM_DECL",
    "_VSET_DECL",
    "_BLOCK_TOK",
    "_DELIM_RE",
    "_NUM_TRANS",
    "_BAD_NUM_SEQ",
    "_OP_NAME_RE",
    "_mask_usda",
    "numbers",
    "_is_ident_char",
    "attr",
    "_find_bracket_span",
    "_parse_variant_selections",
    "_parse_usda_tree",
    "_extract_xform_ops",
    "_transform",
    "_read_axis_token",
    "_points",
    "_primitive_world_bounds",
    "component_geometry",
    "read_asset",
    "_read",
]
