#!/usr/bin/env python3
"""
build_multilabel_dataset.py  --  multi-label COCO set for probe capacity (pipeline v3.3)
=======================================================================================

Writes

    <output>/
        images/<file_name>.jpg          copied from COCO val2017
        labels.json                     {"categories": [80 names], "images": [{"file", "labels": [cat idx]}]}
        categories.json                 the 80 names in index order

Images are sampled BALANCED on one behaviour category (default "bottle": half of the
images contain it, half do not), so the same set serves the yes/no behaviour of
Stage 0 / the attacks (``--dataset cocoml:<output>:bottle``) and the probe-capacity
measurement over all 80 categories (``csc_vlm.data.load_multilabel``).

One-command build (downloads COCO val2017 + annotations if missing):

    python scripts/build_multilabel_dataset.py --download --output data/coco_multilabel --n 480

Deterministic for a given --seed; the sampled ids are listed in labels.json.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_person_dataset import download_coco  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Build a balanced multi-label COCO folder for probe capacity")
    ap.add_argument("--download", action="store_true", help="fetch COCO val2017 + annotations if missing")
    ap.add_argument("--coco-root", default="coco_download")
    ap.add_argument("--coco-images", default="", help="images dir (default <coco-root>/val2017)")
    ap.add_argument("--coco-ann", default="", help="instances json (default <coco-root>/annotations/instances_val2017.json)")
    ap.add_argument("--output", default="data/coco_multilabel")
    ap.add_argument("--balance-category", default="bottle",
                    help="behaviour category; half of the images contain it, half do not")
    ap.add_argument("--n", type=int, default=480, help="total images (even); 480 = 256 eval + 144 monitor + slack")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symlink", action="store_true")
    args = ap.parse_args()

    coco_root = Path(args.coco_root)
    if args.download:
        print(f"[coco] preparing COCO under {coco_root} ...")
        download_coco(coco_root)
    coco_images = Path(args.coco_images) if args.coco_images else coco_root / "val2017"
    coco_ann = Path(args.coco_ann) if args.coco_ann else coco_root / "annotations" / "instances_val2017.json"
    if not coco_ann.exists():
        raise FileNotFoundError(f"annotations not found at {coco_ann}; run with --download or pass --coco-ann")
    if not coco_images.is_dir():
        raise FileNotFoundError(f"image dir not found at {coco_images}; run with --download or pass --coco-images")

    print(f"Loading annotations from {coco_ann} ...")
    with open(coco_ann, encoding="utf-8") as f:
        coco = json.load(f)
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    cid_to_idx = {c["id"]: j for j, c in enumerate(cats)}
    id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
    present = {iid: set() for iid in id_to_file}
    for a in coco["annotations"]:            # crowd annotations count as presence too
        present[a["image_id"]].add(cid_to_idx[a["category_id"]])
    bal = args.balance_category.strip()
    if bal not in names:
        raise ValueError(f"category {bal!r} not in COCO; available: {names}")
    bj = names.index(bal)
    ids_pos = sorted(i for i, s in present.items() if bj in s and (coco_images / id_to_file[i]).exists())
    ids_neg = sorted(i for i, s in present.items() if bj not in s and (coco_images / id_to_file[i]).exists())
    half = args.n // 2
    if len(ids_pos) < half or len(ids_neg) < half:
        raise ValueError(f"not enough images: {len(ids_pos)} with {bal!r}, {len(ids_neg)} without; lower --n")
    rng = np.random.default_rng(args.seed)
    sel = [int(x) for x in rng.choice(ids_pos, half, replace=False)] + \
          [int(x) for x in rng.choice(ids_neg, half, replace=False)]
    rng.shuffle(sel)

    out = Path(args.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    for iid in sel:
        fn = id_to_file[iid]
        src, dst = coco_images / fn, out / "images" / fn
        if not dst.exists():
            if args.symlink:
                os.symlink(src.resolve(), dst)
            else:
                shutil.copy2(src, dst)
        recs.append({"file": fn, "coco_id": int(iid), "labels": sorted(int(j) for j in present[iid])})
    meta = {"categories": names, "balance_category": bal, "seed": args.seed, "n": len(recs),
            "source": "COCO val2017 instances", "images": recs}
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(out / "categories.json", "w", encoding="utf-8") as f:
        json.dump(names, f, indent=1)
    counts = np.zeros(len(names), int)
    for r in recs:
        counts[r["labels"]] += 1
    rich = [(names[j], int(counts[j])) for j in np.argsort(-counts) if counts[j] >= 16]
    print(f"\nWrote {len(recs)} images to {out} ({half} with {bal!r}, {half} without).")
    print(f"Categories with >= 16 positives ({len(rich)}): " + ", ".join(f"{n}={c}" for n, c in rich[:30])
          + (" ..." if len(rich) > 30 else ""))
    print(f"\nUse with:  --dataset cocoml:{out}:{bal.replace(' ', '_')}")


if __name__ == "__main__":
    main()
