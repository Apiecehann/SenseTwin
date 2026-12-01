"""Catalog and physical solver driver loader for SenseTwin-SonicBench (91 scenes, 348 variants)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.paths import REPO_ROOT

SONIC_ASSETS_DIR = REPO_ROOT / "assets" / "sonic_bench"
SONIC_CATALOG_PATH = SONIC_ASSETS_DIR / "catalog.json"

SONIC_FAMILIES: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")
SONIC_VARIANTS: tuple[str, ...] = ("A", "B", "C", "D")


@dataclass(frozen=True, slots=True)
class SonicVariantSpec:
    variant: str
    label_en: str
    label_zh: str
    description_en: str
    description_zh: str
    duration_s: float
    frames: int
    fps: float
    contact_tau_s: float
    driver_rel: str

    @property
    def driver_path(self) -> Path:
        return SONIC_ASSETS_DIR / self.driver_rel


@dataclass(frozen=True, slots=True)
class SonicSceneSpec:
    scene_id: str          # e.g. "P1/01_tap"
    driver_stem: str       # e.g. "P1_01_tap"
    family: str            # "P1" .. "P7"
    family_title: str
    mechanism: str
    title_en: str
    title_zh: str
    description_en: str
    description_zh: str
    sim_env_id: str | None
    variants: dict[str, SonicVariantSpec]


def normalize_scene_id(scene_id: str) -> str:
    s = scene_id.strip()
    if "/" in s:
        p, rest = s.split("/", 1)
        return f"{p.upper()}/{rest}"
    if "_" in s and s[:2].upper() in SONIC_FAMILIES:
        p, rest = s.split("_", 1)
        return f"{p.upper()}/{rest}"
    return s


@lru_cache(maxsize=1)
def all_sonic_scenes() -> dict[str, SonicSceneSpec]:
    raw = json.loads(SONIC_CATALOG_PATH.read_text(encoding="utf-8"))
    out: dict[str, SonicSceneSpec] = {}
    for row in raw["scenes"]:
        v_map = {
            vk: SonicVariantSpec(**vv)
            for vk, vv in row["variants"].items()
        }
        spec = SonicSceneSpec(
            scene_id=row["scene_id"],
            driver_stem=row["driver_stem"],
            family=row["family"],
            family_title=row["family_title"],
            mechanism=row["mechanism"],
            title_en=row["title_en"],
            title_zh=row["title_zh"],
            description_en=row["description_en"],
            description_zh=row["description_zh"],
            sim_env_id=row.get("sim_env_id"),
            variants=v_map,
        )
        out[spec.scene_id] = spec
    return out


def get_sonic_scene(scene_id: str) -> SonicSceneSpec:
    norm = normalize_scene_id(scene_id)
    scenes = all_sonic_scenes()
    if norm not in scenes:
        raise KeyError(f"Unknown SenseTwin-SonicBench scene {scene_id!r} (normalized {norm!r}); total={len(scenes)}")
    return scenes[norm]


def sonic_scenes_by_family() -> dict[str, list[SonicSceneSpec]]:
    grouped: dict[str, list[SonicSceneSpec]] = {f: [] for f in SONIC_FAMILIES}
    for sc in all_sonic_scenes().values():
        grouped[sc.family].append(sc)
    return grouped


def load_sonic_driver(scene_id: str, variant: str = "A") -> dict[str, Any]:
    sc = get_sonic_scene(scene_id)
    v = variant.upper().strip()
    if v not in sc.variants:
        raise KeyError(f"Variant {variant!r} not in {tuple(sc.variants.keys())} for {sc.scene_id}")
    vspec = sc.variants[v]
    with np.load(vspec.driver_path, allow_pickle=False) as z:
        times = np.asarray(z["times"], dtype=np.float64)
        energy = np.asarray(z["event_energy_j"], dtype=np.float64)
        power = np.asarray(z["power_w"], dtype=np.float64)
        bright = np.asarray(z["brightness"], dtype=np.float64) if "brightness" in z.files else np.full_like(times, 0.5)
        tau = float(np.asarray(z["contact_tau_s"]).reshape(-1)[0]) if "contact_tau_s" in z.files else vspec.contact_tau_s
        dur = float(np.asarray(z["duration_s"]).reshape(-1)[0]) if "duration_s" in z.files else vspec.duration_s
    return {
        "scene": sc,
        "variant_spec": vspec,
        "times": times,
        "event_energy_j": energy,
        "power_w": power,
        "brightness": bright,
        "contact_tau_s": tau,
        "duration_s": dur,
    }
