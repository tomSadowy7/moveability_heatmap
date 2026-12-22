"""VoMP baseline (Dagli et al., NVIDIA, ICLR 2026; third_party/vomp): volumetric material properties from the object's
3D mesh -> mass -> force. Runs in third_party/vomp_env (Python 3.11 venv with PyTorch, plus Blender 4.2 as a
module), with our xformers stand-in (baselines/force/vomp_shims) for its attention:

    cd third_party/vomp && ATTN_BACKEND=xformers PYTHONPATH=../../baselines/force/vomp_shims:../.. \
        ../vomp_env/bin/python ../../baselines/force/vomp_run.py --objects ../../data/siphy_rooms_sample40/objects.jsonl \
        --out ../../data/siphy_rooms_sample40/results/vomp_mass.json

VoMP sees the asset's TRUE, complete 3D mesh (oracle geometry, all sides), with the same appearance as in our
renders: the asset's textures, or for HILO the flat colour we assigned. It is a property of the asset, so it runs once
per asset (cached in --work) and every appearance of the asset gets the same mass.

Mass: VoMP voxelises the object as a SOLID in a 64^3 grid over its normalised bounding box (largest side = 1) and
predicts a density for every voxel (or a random 32768 of them for large objects). mass = mean predicted density x
number of solid voxels x voxel volume, voxel side = largest side in metres / 64. Closed hollow objects are therefore
filled unless VoMP predicts low density inside (VoMP targets simulation material fields, not mass).
Output: {object name (as in --objects): mass in kg}, plus per-asset details in --work/<asset>/vomp_mass.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def asset_glb(name, lib, out):
    """One GLB per asset: every visual part, with its texture (UVs from the OBJ) or its flat colour (HILO).
    Semi-transparent colours (27 HILO glass / clear-plastic assets) are made opaque, same colour: VoMP's mesh path
    refuses transparent materials without the source USD. Returns (extent, made_opaque)."""
    made_opaque = False
    import trimesh
    from PIL import Image
    meshes = []
    for v in lib[name]["visuals"]:
        m = trimesh.load(REPO / v["mesh"], process=False, force="mesh")
        uv = getattr(m.visual, "uv", None)
        if v.get("texture") and uv is not None:
            mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(REPO / v["texture"]).convert("RGB"),
                                                      metallicFactor=0.0, roughnessFactor=0.8)
            m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        else:
            rgba = np.array(v.get("rgba", [0.7, 0.7, 0.7, 1.0]), float)
            made_opaque |= bool(rgba[3] < 1)
            rgba[3] = 1.0
            mat = trimesh.visual.material.PBRMaterial(baseColorFactor=(rgba * 255).astype(np.uint8),
                                                      metallicFactor=0.0, roughnessFactor=0.8, alphaMode="OPAQUE")
            m.visual = trimesh.visual.TextureVisuals(material=mat)
        meshes.append(m)
    trimesh.Scene(meshes).export(out)
    lo = np.min([m.bounds[0] for m in meshes], 0)
    hi = np.max([m.bounds[1] for m in meshes], 0)
    return (hi - lo).tolist(), made_opaque


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", required=True, help="objects.jsonl from siphy_prepare (name, key, id)")
    ap.add_argument("--gt", default=str(REPO / "data/vlm_baseline/gt.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=str(REPO / "data/vomp_assets"))
    ap.add_argument("--config", default="weights/vomp_1_1/inference.json")
    ap.add_argument("--views", type=int, default=150)
    ap.add_argument("--keep-work", action="store_true",
                    help="keep VoMP's per-asset working files (renders, voxels; ~90 MB per asset). By default they are "
                         "deleted once the asset's vomp_mass.json is written: only that file is used")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from asset_curation.library import _by_name
    lib = _by_name()
    gt = {}
    for line in open(a.gt):
        v = json.loads(line)
        for o in v["objects"]:
            gt[f"{v['key']}_{o['id']:02d}"] = o
    rows = [json.loads(l) for l in open(a.objects)]
    assets = sorted({gt[r["name"]]["asset"] for r in rows})
    print(f"{len(rows)} objects, {len(assets)} distinct assets", flush=True)

    from vomp.inference import Vomp
    model = Vomp.from_checkpoint(config_path=a.config, use_trt=False)
    work = Path(a.work)
    per_asset = {}
    t0 = time.time()
    for i, name in enumerate(assets):
        d = work / name
        res_path = d / "vomp_mass.json"
        if res_path.exists():
            per_asset[name] = json.loads(res_path.read_text())
            continue
        d.mkdir(parents=True, exist_ok=True)
        glb = d / f"{name}.glb"
        extent, made_opaque = asset_glb(name, lib, glb)
        try:
            r = model.get_mesh_materials(str(glb), output_dir=str(d / "vomp"), num_views=a.views,
                                         query_points="voxel_centers")
        except Exception as e:                       # logged and left out (scored as not answered), not fatal
            print(f"  {i + 1}/{len(assets)} {name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        man = json.loads((d / "vomp" / "transforms.json").read_text()) if (d / "vomp" / "transforms.json").exists() \
            else None
        scale = float(man["normalization"]["source_scale"]) if man else float(max(extent))
        n_solid = len(np.load(d / "vomp" / "voxels" / "voxel_metadata.npz")["indices"])
        rho = np.asarray(r["density"], float)
        mass = float(rho.mean() * n_solid * (scale / 64) ** 3)
        per_asset[name] = dict(mass_kg=mass, mean_density=float(rho.mean()), median_density=float(np.median(rho)),
                               n_solid_voxels=int(n_solid), n_predicted=int(len(rho)), largest_side_m=scale,
                               extent_m=extent, made_opaque=made_opaque, true_mass_kg=float(lib[name]["mass"]))
        res_path.write_text(json.dumps(per_asset[name], indent=1))
        if not a.keep_work:
            import shutil
            shutil.rmtree(d / "vomp", ignore_errors=True)
        print(f"  {i + 1}/{len(assets)} {name}: {mass:.3f} kg (true {lib[name]['mass']:.3f}), mean density "
              f"{rho.mean():.0f} kg/m3, {n_solid} solid voxels, {(time.time() - t0) / (i + 1):.0f} s/asset", flush=True)
    # the asset's mass at its native size x scale^3: rooms scale each object by its size augmentation (gt "scale";
    # room_v3's gt.jsonl has no scale field, so its VoMP masses were the unscaled asset's)
    out = {r["name"]: per_asset[gt[r["name"]]["asset"]]["mass_kg"] * gt[r["name"]].get("scale", 1.0) ** 3
           for r in rows if gt[r["name"]]["asset"] in per_asset}
    print(f"{len(per_asset)}/{len(assets)} assets done, {len(out)}/{len(rows)} objects")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
