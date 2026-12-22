"""Find the flat, upward-facing surfaces of a furniture asset (table tops, shelf boards, cabinet tops).

Vertical rays are cast down through the asset's collision pieces (what objects physically rest on) on a regular grid.
Walking down each ray, a hit with an upward normal while no piece is above-and-around marks free surface; the gap to
the next solid above it is the clearance. Hits are grouped into levels by height. Cached per asset in
assets/<source>/<id>/surfaces.npz.

    surfaces(entry) -> list of dict(z, mask (bool grid), x0, y0, res, clear (grid, m), area)
    (grid coordinates in the asset frame: x = x0 + i * res, y = y0 + j * res)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

RES = 0.02            # grid step (m)
MIN_NZ = 0.8          # how flat a face must be to count as a surface
LEVEL_TOL = 0.015     # hits within this height belong to one level
MIN_AREA = 0.02       # m^2; smaller levels are ignored
MIN_Z = 0.04          # ignore surfaces this close to the floor (feet, bottom rails)
MAX_CLEAR = 1.0       # clearance cap for open tops


def _hits(cols, xs, ys, ztop):
    """Intersections of vertical rays (one per grid point) with all collision triangles: done directly in the xy
    plane (point-in-triangle + barycentric height), each triangle only against the grid points under its bbox."""
    import trimesh
    meshes = [trimesh.load(c, force="mesh", process=False) for c in cols]
    loc, ray, nzs, piece = [], [], [], []
    nx, ny = len(xs), len(ys)
    for k, m in enumerate(meshes):
        T = np.asarray(m.vertices)[np.asarray(m.faces)]                  # (F, 3, 3)
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nz = N[:, 2] / np.maximum(np.linalg.norm(N, axis=1), 1e-12)
        for t, n_z in zip(T, nz):
            if abs(n_z) < 1e-3:
                continue                                                  # vertical face: never hit by a vertical ray
            lo, hi = t[:, :2].min(0), t[:, :2].max(0)
            i0, i1 = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0], side="right")
            j0, j1 = np.searchsorted(ys, lo[1]), np.searchsorted(ys, hi[1], side="right")
            if i0 >= i1 or j0 >= j1:
                continue
            I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
            P = np.stack([xs[I.ravel()], ys[J.ravel()]], 1)
            a, b, c = t[0, :2], t[1, :2], t[2, :2]
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-14:
                continue
            l1 = ((b[1] - c[1]) * (P[:, 0] - c[0]) + (c[0] - b[0]) * (P[:, 1] - c[1])) / den
            l2 = ((c[1] - a[1]) * (P[:, 0] - c[0]) + (a[0] - c[0]) * (P[:, 1] - c[1])) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            if not inside.any():
                continue
            z = l1 * t[0, 2] + l2 * t[1, 2] + l3 * t[2, 2]
            sel = np.nonzero(inside)[0]
            loc.append(np.stack([P[sel, 0], P[sel, 1], z[sel]], 1))
            ray.append(I.ravel()[sel] * ny + J.ravel()[sel])
            nzs.append(np.full(len(sel), n_z))
            piece.append(np.full(len(sel), k))
    if not loc:
        return (nx, ny), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
    return (nx, ny), np.concatenate(loc), np.concatenate(ray), np.concatenate(nzs), np.concatenate(piece)


def compute(cols, extent):
    ex, ey, ez = extent
    xs = np.arange(-ex / 2 + RES / 2, ex / 2, RES)
    ys = np.arange(-ey / 2 + RES / 2, ey / 2, RES)
    shape, loc, ray, nz, piece = _hits(cols, xs, ys, ez)
    n = shape[0] * shape[1]
    surf_z = [[] for _ in range(n)]
    surf_c = [[] for _ in range(n)]
    order = np.lexsort((-loc[:, 2], ray))
    for r in np.unique(ray):
        idx = order[np.searchsorted(ray[order], r):np.searchsorted(ray[order], r, side="right")]
        inside, ceiling = set(), ez + MAX_CLEAR
        for h in idx:                                   # top to bottom
            z, p = loc[h, 2], piece[h]
            if nz[h] > 0.05:                            # entering piece p (going down)
                if not inside and nz[h] >= MIN_NZ and z >= MIN_Z:
                    surf_z[r].append(z)
                    surf_c[r].append(min(ceiling - z, MAX_CLEAR))
                inside.add(p)
            elif nz[h] < -0.05:                         # leaving piece p
                inside.discard(p)
                if not inside:
                    ceiling = z
    allz = np.array(sorted(z for zs in surf_z for z in zs))
    if len(allz) == 0:
        return []
    levels, start = [], 0
    for i in range(1, len(allz) + 1):
        if i == len(allz) or allz[i] - allz[i - 1] > LEVEL_TOL:
            levels.append(float(np.median(allz[start:i])))
            start = i
    out = []
    for zl in levels:
        mask = np.zeros(n, bool)
        clear = np.zeros(n)
        for r in range(n):
            for z, c in zip(surf_z[r], surf_c[r]):
                if abs(z - zl) <= LEVEL_TOL:
                    mask[r], clear[r] = True, c
        area = mask.sum() * RES * RES
        if area >= MIN_AREA:
            out.append(dict(z=zl, mask=mask.reshape(shape), clear=clear.reshape(shape), x0=float(xs[0]),
                            y0=float(ys[0]), res=RES, area=float(area)))
    return out


@lru_cache(maxsize=256)
def _cached(name):
    from asset_curation.library import _by_name, asset_files
    e = _by_name()[name]
    _, cols = asset_files(name)
    cache = Path(cols[0]).parent / "surfaces.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["levels"])
    lv = compute(cols, e["extent"])
    np.savez(cache, levels=np.array(lv, dtype=object))
    return lv


def surfaces(entry):
    return _cached(entry["name"])
