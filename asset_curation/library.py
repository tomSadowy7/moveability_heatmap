"""Object library for room_v3: one interface over the asset indexes (all masses measured / published).

    v3  ABO tabletop (asset_curation/indexes/abo_index.json, listing weights) + YCB (ycb_index.json, Calli et al. 2015) + ASOS
        (asos_index.json, Chumbley et al. 2025) + HILO (hilo_index.json, weighed by the authors) + ABO small floor
        furniture (abo_floor_index.json) + ABO room furniture (abo_furniture_index.json)
    v4  v3 + Google Scanned Objects with web-sourced, reviewed masses (gso_v4_index.json; asset_curation/gso.py)

Every entry has: name, source, extent (x, y, z, m), zmin, rxy (footprint radius), density (kg/m^3 over the convex
collision volume), mass, mass_source, split ("train" / "test": held-out assets, ~20 %, by a hash of the id),
visuals and collision (paths relative to the repo). `asset_files(name)` returns the visual parts
[(mesh, texture or None, rgba)] and the collision pieces as absolute paths.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ABO_INDEX = Path(__file__).parent / "indexes" / "abo_index.json"
YCB_INDEX = Path(__file__).parent / "indexes" / "ycb_index.json"
ASOS_INDEX = Path(__file__).parent / "indexes" / "asos_index.json"
ABO_FLOOR_INDEX = Path(__file__).parent / "indexes" / "abo_floor_index.json"   # small furniture, placement="floor"
HILO_INDEX = Path(__file__).parent / "indexes" / "hilo_index.json"   # measured masses, assigned flat colours
ABO_FURN_INDEX = Path(__file__).parent / "indexes" / "abo_furniture_index.json"   # room furniture, placement="furniture"
ABO_SHELF_INDEX = Path(__file__).parent / "indexes" / "abo_shelf_index.json"   # extra shelves of the reach scenes; by name only, not in v3 / v4
GSO_INDEX = Path(__file__).parent / "indexes" / "gso_v4_index.json"   # room_v4 GSO (web-sourced masses)
V3 = (ABO_INDEX, YCB_INDEX, ASOS_INDEX, ABO_FLOOR_INDEX, HILO_INDEX, ABO_FURN_INDEX)
LIBRARIES = {"v3": V3, "v4": V3 + (GSO_INDEX,)}


@lru_cache(maxsize=8)
def _entries(library: str):
    if library not in LIBRARIES:
        raise ValueError(f"unknown object library {library!r}")
    if library == "v4" and not GSO_INDEX.exists():
        raise FileNotFoundError(f"{GSO_INDEX} missing: run python -m asset_curation.gso convert")
    out = []
    for p in LIBRARIES[library]:
        if p.exists():
            out += json.loads(p.read_text())
    return tuple(out)


def load_library(library: str, split: str = "train"):
    return [a for a in _entries(library) if split == "all" or a["split"] == split]


@lru_cache(maxsize=None)
def _by_name():
    d = {}
    for a in _entries("v4" if GSO_INDEX.exists() else "v3"):     # v4 is a superset of v3
        d.setdefault(a["name"], a)
    if ABO_SHELF_INDEX.exists():
        for a in json.loads(ABO_SHELF_INDEX.read_text()):
            d.setdefault(a["name"], a)
    return d


def asset_files(name: str):
    """Visual parts [(mesh, texture|None, rgba)] and collision mesh paths for an asset name (absolute paths)."""
    a = _by_name()[name]
    vis = [(str(REPO / v["mesh"]), str(REPO / v["texture"]) if v["texture"] else None, v["rgba"]) for v in a["visuals"]]
    return vis, [str(REPO / c) for c in a["collision"]]
