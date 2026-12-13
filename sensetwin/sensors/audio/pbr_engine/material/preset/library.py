"""Acoustic library built from material presets."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .catalog import MATERIAL_PRESETS
from .material_preset import PBRMaterialPreset

_KeywordSpec = tuple[tuple[str, ...], tuple[str, ...], str]

# Ordered keyword fallbacks for free-form material names. The order is the
# precedence the sequential chain had: the first entry with a keyword hit wins.
_KEYWORD_PRESETS: tuple[_KeywordSpec, ...] = (
    (("oil",), (), "heavy_oil"),
    (("visc", "syrup"), (), "viscous_liquid"),
    (("milk",), (), "milk_liquid"),
    (("water", "coffee", "liquid"), (), "water_coffee"),
    (("cork",), (), "cork"),
    (("drawer", "runner"), (), "wood_drawer_runner"),
    (("hinge", "bearing"), (), "lubricated_hinge_bearing"),
    (("thread", "screw"), (), "metal_screw_thread"),
    (("mortise", "key", "lock"), (), "brass_mortise_lock"),
    (("stainless",), (), "stainless_steel"),
    (("copper", "brass", "spring"), (), "copper_spring"),
    (("alum", "blade", "spatula"), (), "aluminum"),
    (("steel", "metal", "pawl", "ratchet"), (), "steel"),
    (("porcelain",), (), "porcelain"),
    (("glass", "bottle"), (), "glass"),
    (("ceram", "bead", "dish"), (), "ceramic"),
    (("stone", "gravel", "abrasive", "sand"), (), "mineral_stone"),
    (("phenolic", "resin"), (), "phenolic_sphere"),
    (("thin shell", "pet"), (), "thin_polymer_shell"),
    (("adhesive", "tape"), (), "adhesive_tape"),
    (("velcro", "hook"), (), "velcro_hook_loop"),
    (("brush", "bristle"), (), "brush_bristle"),
    (("rope", "braid"), (), "braided_rope"),
    (("open-cell", "sponge", "cushion"), (), "open_cell_foam"),
    (("foam", "wipe"), (), "soft_foam"),
    (("fabric", "cloth", "sheet", "woven", "yarn"), (), "fabric"),
    (("cardboard",), (), "cardboard"),
    (("paper",), (), "paper"),
    (("crisp", "cell interior"), (), "crisp_produce"),
    (("dough", "viscoelastic", "soft"), ("wood",), "dough_soft"),
    (("fine_grain", "rice", "wood_soft_2"), (), "fine_grain"),
    (("sunflower", "seed"), (), "seed_grain"),
    (("bean", "chickpea", "grain"), (), "bean_grain"),
    (("thin_wood", "box", "lid"), (), "thin_wood_shell"),
    (("elastic_rubber",), (), "elastic_rubber"),
    (("damp", "rubber", "mat"), (), "damped_mat"),
    (("chute", "track", "plastic"), (), "rigid_chute"),
    (("hardwood", "block", "board"), (), "hardwood"),
)

_DEFAULT_PRESET = "wood_medium"


def _payload_bytes(value) -> int:
    """Array bytes retained by a strip or grain cache entry."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, tuple):
        return sum(map(_payload_bytes, value))
    return 0


class _StripCache(OrderedDict):
    """Count- and array-byte-bounded LRU; oversized values stay uncached."""

    def __init__(self, *, max_entries=64, max_bytes=64 * 1024 * 1024):
        super().__init__()
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._bytes = 0

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        size = _payload_bytes(value)
        if size > self.max_bytes:
            return
        old = super().pop(key, None)
        self._bytes -= _payload_bytes(old)
        while self._full(size):
            _, evicted = super().popitem(last=False)
            self._bytes -= _payload_bytes(evicted)
        super().__setitem__(key, value)
        self._bytes += size

    def _full(self, size):
        return bool(self) and (len(self) >= self.max_entries
                               or self._bytes + size > self.max_bytes)

    def clear(self):
        """Release all retained arrays; idempotent."""
        super().clear()
        self._bytes = 0


def _keyword_hit(key: str, keywords: tuple[str, ...],
                 exclusions: tuple[str, ...]) -> bool:
    """Keyword match with the negative filter an entry carries."""
    if any(word in key for word in exclusions):
        return False
    return any(word in key for word in keywords)


def _preset_for_keywords(key: str) -> PBRMaterialPreset | None:
    """First declared preset whose keywords name the material."""
    for keywords, exclusions, name in _KEYWORD_PRESETS:
        if _keyword_hit(key, keywords, exclusions):
            return MATERIAL_PRESETS[name]
    return None


class PBRAcousticLibrary:
    """Resolves SI material tribology presets and laser-scanned ScrapeMaterials `.bytes` strips."""

    def __init__(
        self,
        p1_v2_assets_root: Path | None = None,
        *,
        scrape_materials_dir: Path | None = None,
    ) -> None:
        if p1_v2_assets_root is not None:
            self.assets_root = Path(p1_v2_assets_root)
        else:
            env_assets = os.environ.get("SENSETWIN_PBR_ASSETS_ROOT")
            self.assets_root = Path(env_assets) if env_assets else (Path(__file__).resolve().parent / "assets")
        if scrape_materials_dir is not None:
            self.scrape_dir = Path(scrape_materials_dir)
        else:
            env_scrape = os.environ.get("SENSETWIN_SCRAPE_MATERIALS_DIR")
            self.scrape_dir = (
                Path(env_scrape)
                if env_scrape
                else (self.assets_root / "vendor" / "clatter" / "Clatter" / "Clatter.Core" / "Data" / "ScrapeMaterials")
            )
        self._strip_cache = _StripCache()
        self._strip_grain_cache = _StripCache()

    def clear_cache(self) -> None:
        """Release prepared strips and grain envelopes; idempotent."""
        self._strip_cache.clear()
        self._strip_grain_cache.clear()

    def get_material(self, key: str) -> PBRMaterialPreset:
        k = key.strip().lower()
        preset = MATERIAL_PRESETS.get(k) or _preset_for_keywords(k)
        return preset or MATERIAL_PRESETS[_DEFAULT_PRESET]

    def _resolve_scrape_strip_path(self, strip_name: str) -> tuple[str, Path]:
        """Resolve canonical `(actual_key, path)` deterministically; raise FileNotFoundError if directory/strips absent."""
        scrape_dir = getattr(self, "scrape_dir", None)
        if scrape_dir is None or not Path(scrape_dir).is_dir():
            raise FileNotFoundError(
                f"Scrape strip directory does not exist: {scrape_dir} (requested strip {strip_name!r})"
            )
        scrape_dir = Path(scrape_dir)
        direct = scrape_dir / f"{strip_name}.bytes"
        if direct.is_file():
            # Preserve exact filename case so distinct files on case-sensitive filesystems never collide.
            return direct.stem, direct
        avail = {p.stem.lower(): p for p in sorted(scrape_dir.glob("*.bytes"), key=lambda p: p.name)}
        if not avail:
            raise FileNotFoundError(
                f"No measured .bytes scrape strips found in {scrape_dir} (requested strip {strip_name!r})"
            )
        cand = avail.get(strip_name.lower()) or avail.get("poplar_wood") or avail[sorted(avail)[0]]
        return cand.stem, cand

    def load_scrape_strip(self, strip_name: str) -> tuple[np.ndarray, float, float]:
        """Return `(raw_heights, spacing_m, raw_roughness_ratio)` from laser-scanned MIT Clatter `.bytes`."""
        if strip_name in self._strip_cache:
            return self._strip_cache[strip_name]
        canon_key, cand = self._resolve_scrape_strip_path(strip_name)
        if canon_key not in self._strip_cache:
            blob = cand.read_bytes()
            if len(blob) < 16 or (len(blob) % 8) != 0:
                raise ValueError(
                    f"Malformed scrape strip {cand}: byte length {len(blob)} must be >= 16 and divisible by 8"
                )
            vals = np.frombuffer(blob, dtype="<f8")
            rough_ratio = float(vals[0])
            raw_h = vals[1:].copy()
            if not math.isfinite(rough_ratio) or raw_h.size < 1 or not np.all(np.isfinite(raw_h)):
                raise ValueError(f"Malformed scrape strip {cand}: header or heights contain non-finite values")
            value = (raw_h, 0.00001394068, rough_ratio)
            self._strip_cache[canon_key] = value
            return value
        return self._strip_cache[canon_key]

    def spatial_profile(self, strip_name, travel_m, aperture_m, seed, correlation_m):
        """Mean slope and its spatial derivative under a translating contact."""
        # Where a material has no laser scan, sample its own correlated
        # roughness prior. Reusing an unrelated scan imports its spectrum.
        if strip_name in self._strip_cache or (self.scrape_dir / (strip_name+".bytes")).is_file():
            heights, dx, _ = self.load_scrape_strip(strip_name)
        else:
            dx = correlation_m/4
            field = np.random.default_rng(seed).standard_normal(16384)
            heights = gaussian_filter1d(field, 2., mode="wrap")
        # The integral of slope over the patch is its endpoint height difference.
        # Averaging the two fractional end samples preserves sub-cell motion.
        n = len(heights)
        x = travel_m / dx + seed % n
        span = np.maximum(aperture_m / dx, 1.)
        def height(coord):
            base = np.floor(coord)
            # Mirror the ends of a finite scan so the tile has no height step.
            period = 2*max(1, n-1)
            i = base.astype(np.int64) % period
            j = (i+1) % period
            a = heights[np.minimum(i, period-i) % n]
            b = heights[np.minimum(j, period-j) % n]
            return a + (coord-base)*(b-a)
        rms = np.sqrt(np.mean(np.diff(heights)**2)) if n > 1 else 0.
        scale = max(rms, 1.e-15)
        front, back = x+span/2, x-span/2
        slope = (height(front)-height(back))/(span*scale)
        # The aperture integral of curvature is the difference between
        # the slopes at its edges. Independent edge slopes add in variance.
        gradient_front = height(front+.5)-height(front-.5)
        gradient_back = height(back+.5)-height(back-.5)
        curvature = (gradient_front-gradient_back)/(span*dx*scale)
        return slope, curvature

    def eval_scrape_grain_envelope(
        self,
        strip_name: str,
        pos_m_48k: np.ndarray,
        seed: int,
        depth: float = 0.20,
    ) -> np.ndarray:
        """Distance-locked macro grain envelope from real MIT Clatter laser-scanned surface strips (zero 1mm low-freq rumble!)."""
        if depth <= 0.0 or len(pos_m_48k) == 0:
            return np.ones(len(pos_m_48k), dtype=np.float64)
        if strip_name in self._strip_grain_cache:
            env_cells, cell_dx_m = self._strip_grain_cache[strip_name]
        else:
            if strip_name in self._strip_cache:
                canon_key = strip_name
                raw_h, dx_m, _ = self._strip_cache[strip_name]
            else:
                canon_key, _ = self._resolve_scrape_strip_path(strip_name)
                raw_h, dx_m, _ = self.load_scrape_strip(strip_name)
            if canon_key not in self._strip_grain_cache:
                # Group into ~3.5 mm macro wood-grain / mineral-pore cells (256 laser samples = 3.57 mm -> ~140 Hz max at 0.5 m/s,
                # strictly modulating broadband amplitude by ±depth rather than additive low-freq pressure -> zero rumble/warble!)
                blk = 256
                n_c = max(16, len(raw_h) // blk)
                need = n_c * blk
                tiled = raw_h[:need] if len(raw_h) >= need else np.resize(raw_h, need)
                dh = np.abs(np.diff(tiled, prepend=tiled[0])).reshape(n_c, blk)
                cell_rms = np.sqrt(np.mean(dh * dh, axis=1) + 1.0e-24)
                log_env = np.log(cell_rms + 1.0e-15)
                log_env -= gaussian_filter1d(log_env, 12.0, mode="wrap")
                std_e = max(float(np.std(log_env)), 1.0e-9)
                norm_env = np.clip(log_env / (2.2 * std_e), -1.0, 1.0)
                env_cells = norm_env.astype(np.float64)
                cell_dx_m = blk * dx_m
                self._strip_grain_cache[canon_key] = (env_cells, cell_dx_m)
            else:
                env_cells, cell_dx_m = self._strip_grain_cache[canon_key]
        n_cells = len(env_cells)
        start_cell = int((seed * 2654435761) % n_cells)
        coord = start_cell + (pos_m_48k / max(cell_dx_m, 1.0e-4))
        i0 = np.floor(coord).astype(np.int64) % n_cells
        i1 = (i0 + 1) % n_cells
        frac = coord - np.floor(coord)
        frac_sm = frac * frac * (3.0 - 2.0 * frac)
        val = (1.0 - frac_sm) * env_cells[i0] + frac_sm * env_cells[i1]
        return 1.0 + depth * val
