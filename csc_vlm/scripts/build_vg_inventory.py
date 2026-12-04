#!/usr/bin/env python3
"""
build_vg_inventory.py  --  large concept inventory (Visual Genome objects + attributes) for the packing test
==========================================================================================================

Step 2 (2026-12-04). The packing / concept-subspace test needs many concepts, not the 20 scene-correlated
COCO labels of v3.3. Visual Genome annotates ~108k images with free-form objects and attributes; ~51k of
them are COCO images (``coco_id`` in image_data.json) and COCO ids are unchanged between 2014 and 2017, so
the COCO val2017 images already on the cluster are reused -- only VG's ANNOTATION files are downloaded,
not its 15 GB of images.

Writes the SAME format as build_multilabel_dataset.py, so every existing loader works unchanged:
    <output>/images/<coco file>, <output>/labels.json {"categories": [...], "images": [{"file", "labels", ...}]}
Concepts are object names ("bottle", "window", ...) and attributes prefixed "attr:" ("attr:white", ...).

  python scripts/build_vg_inventory.py --download --vg-root vg_download \\
         --coco-images coco_download/val2017 --output data/vg_inventory --n 600
  # then, e.g.:
  python scripts/run_m3_contrast.py --model llava --dataset cocoml:data/vg_inventory:bottle --out runs_m3/llava_vg

Annotation URLs (Visual Genome 1.2/1.4 release): image_data.json.zip, objects.json.zip, attributes.json.zip
under https://homes.cs.washington.edu/~ranjaykrishna/visualgenome/data/dataset/ . If the download fails,
fetch them manually into --vg-root (unzipped).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np

VG_BASE = "https://homes.cs.washington.edu/~ranjaykrishna/visualgenome/data/dataset/"
VG_FILES = ("image_data.json", "objects.json", "attributes.json")


def _norm(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def object_names(entry: Dict) -> List[str]:
    """Canonical object name: the WordNet synset head when present (bottle.n.01 -> bottle), else the first name."""
    syn = entry.get("synsets") or []
    if syn:
        return [_norm(syn[0].split(".")[0])]
    names = entry.get("names") or ([entry["name"]] if "name" in entry else [])
    return [_norm(names[0])] if names else []


def build_inventory(image_data: Iterable[Dict], objects: Iterable[Dict], attributes: Iterable[Dict],
                    available_files: Set[str], n_objects: int = 150, n_attributes: int = 100,
                    min_images: int = 16) -> Dict:
    """Pure function (testable). Returns {"concepts": [...], "images": [{"file", "coco_id", "vg_id",
    "concepts": set}]} restricted to VG images whose COCO file is available."""
    vg2file = {}
    for r in image_data:
        cid = r.get("coco_id")
        if cid is None:
            continue
        fn = f"{int(cid):012d}.jpg"
        if fn in available_files:
            vg2file[int(r.get("image_id", r.get("id")))] = (fn, int(cid))
    per: Dict[int, Set[str]] = {k: set() for k in vg2file}
    for r in objects:
        iid = int(r.get("image_id", r.get("id", -1)))
        if iid in per:
            for o in r.get("objects", []):
                per[iid].update(object_names(o))
    for r in attributes:
        iid = int(r.get("image_id", r.get("id", -1)))
        if iid in per:
            for o in r.get("attributes", []):
                for a in o.get("attributes") or []:
                    a = _norm(a)
                    if a:
                        per[iid].add("attr:" + a)
    cnt = Counter(c for s in per.values() for c in s)
    n_img = len(per)
    ok = {c: k for c, k in cnt.items() if k >= min_images and n_img - k >= min_images}
    objs = [c for c, _ in sorted(ok.items(), key=lambda t: (-t[1], t[0])) if not c.startswith("attr:")][:n_objects]
    atts = [c for c, _ in sorted(ok.items(), key=lambda t: (-t[1], t[0])) if c.startswith("attr:")][:n_attributes]
    concepts = objs + atts
    cset = set(concepts)
    images = [{"file": vg2file[k][0], "coco_id": vg2file[k][1], "vg_id": k, "concepts": per[k] & cset}
              for k in sorted(per)]
    return {"concepts": concepts, "images": images}


def select_balanced(inv: Dict, behaviour: str, n: int, seed: int) -> List[Dict]:
    pos = [im for im in inv["images"] if behaviour in im["concepts"]]
    neg = [im for im in inv["images"] if behaviour not in im["concepts"]]
    half = n // 2
    if len(pos) < half or len(neg) < half:
        raise ValueError(f"not enough images: {len(pos)} with {behaviour!r}, {len(neg)} without; lower --n "
                         f"or add COCO train2017 images (--coco-images)")
    rng = np.random.default_rng(seed)
    sel = [pos[i] for i in rng.choice(len(pos), half, replace=False)] + \
          [neg[i] for i in rng.choice(len(neg), half, replace=False)]
    order = rng.permutation(len(sel))
    return [sel[i] for i in order]


def _download(vg_root: Path):
    import urllib.request
    vg_root.mkdir(parents=True, exist_ok=True)
    for name in VG_FILES:
        if (vg_root / name).exists():
            continue
        z = vg_root / (name + ".zip")
        if not z.exists():
            print(f"[vg] downloading {VG_BASE + name}.zip ...", flush=True)
            urllib.request.urlretrieve(VG_BASE + name + ".zip", z)
        with zipfile.ZipFile(z) as f:
            f.extractall(vg_root)
        if not (vg_root / name).exists():                      # some archives nest a folder
            hits = list(vg_root.rglob(name))
            if not hits:
                raise FileNotFoundError(f"{name} not found after unzipping {z}")
            shutil.move(str(hits[0]), vg_root / name)


def main():
    ap = argparse.ArgumentParser(description="Visual Genome concept inventory on COCO images (packing test)")
    ap.add_argument("--vg-root", default="vg_download")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--coco-images", default="coco_download/val2017")
    ap.add_argument("--output", default="data/vg_inventory")
    ap.add_argument("--behaviour", default="bottle", help="concept the yes/no behaviour asks about (balanced)")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-objects", type=int, default=150)
    ap.add_argument("--n-attributes", type=int, default=100)
    ap.add_argument("--min-images", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symlink", action="store_true")
    a = ap.parse_args()
    vg_root = Path(a.vg_root)
    if a.download:
        _download(vg_root)
    for name in VG_FILES:
        if not (vg_root / name).exists():
            sys.exit(f"missing {vg_root / name}; run with --download or place the unzipped VG file there")
    coco = Path(a.coco_images)
    if not coco.is_dir():
        sys.exit(f"COCO image dir not found: {coco}")
    avail = {p.name for p in coco.iterdir() if p.suffix.lower() == ".jpg"}
    print(f"[vg] {len(avail)} COCO images available; loading VG annotations ...", flush=True)
    with open(vg_root / "image_data.json", encoding="utf-8") as f:
        image_data = json.load(f)
    with open(vg_root / "objects.json", encoding="utf-8") as f:
        objects = json.load(f)
    with open(vg_root / "attributes.json", encoding="utf-8") as f:
        attributes = json.load(f)
    inv = build_inventory(image_data, objects, attributes, avail, a.n_objects, a.n_attributes, a.min_images)
    beh = _norm(a.behaviour)
    print(f"[vg] {len(inv['images'])} VG images on available COCO files; {len(inv['concepts'])} concepts "
          f"(>= {a.min_images} positives and negatives)")
    if beh not in inv["concepts"]:
        sys.exit(f"behaviour concept {beh!r} is not in the inventory; frequent objects: {inv['concepts'][:30]}")
    sel = select_balanced(inv, beh, a.n, a.seed)
    out = Path(a.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    cats = inv["concepts"]
    cidx = {c: j for j, c in enumerate(cats)}
    recs = []
    for im in sel:
        src, dst = coco / im["file"], out / "images" / im["file"]
        if not dst.exists():
            os.symlink(src.resolve(), dst) if a.symlink else shutil.copy2(src, dst)
        recs.append({"file": im["file"], "coco_id": im["coco_id"], "vg_id": im["vg_id"],
                     "labels": sorted(cidx[c] for c in im["concepts"])})
    meta = {"categories": cats, "balance_category": beh, "seed": a.seed, "n": len(recs),
            "source": "Visual Genome objects+attributes on COCO images", "images": recs}
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(out / "categories.json", "w", encoding="utf-8") as f:
        json.dump(cats, f, indent=1)
    Y = np.zeros((len(recs), len(cats)), int)
    for i, r in enumerate(recs):
        Y[i, r["labels"]] = 1
    rich = int(((Y.sum(0) >= 16) & (len(recs) - Y.sum(0) >= 16)).sum())
    print(f"\nWrote {len(recs)} images, {len(cats)} concepts ({rich} with >= 16 positives and negatives here) to {out}")
    print(f"Use with:  --dataset cocoml:{out}:{beh.replace(' ', '_')}")


if __name__ == "__main__":
    main()
