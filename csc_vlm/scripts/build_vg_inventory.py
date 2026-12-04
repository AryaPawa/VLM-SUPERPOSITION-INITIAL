#!/usr/bin/env python3
"""
build_vg_inventory.py  --  large concept inventory (Visual Genome objects + attributes) for the packing test
==========================================================================================================

Step 2 (2026-12-04), revised in Step 3. The packing / concept-subspace test needs many concepts, not the 20
scene-correlated COCO labels of v3.3. Visual Genome annotates ~108k images with free-form objects and
attributes; ~51k of them are COCO images (``coco_id`` in image_data.json). COCO ids are unchanged between
2014 and 2017, so every such image is either in COCO train2017 or val2017 under ``<coco_id:012d>.jpg``.
Only VG's ANNOTATION zips are downloaded (not its 15 GB of images), and they are read straight from the
zip files as a stream (a few hundred MB of RAM, safe on a login node). The balanced selection is drawn
from ALL ~51k VG-COCO images; selected images found in --coco-images are copied, the rest (a few hundred
small JPEGs) are fetched one by one from images.cocodataset.org (--no-fetch: use local images only).

Writes the SAME format as build_multilabel_dataset.py, so every existing loader works unchanged:
    <output>/images/<coco file>, <output>/labels.json {"categories": [...], "images": [{"file", "labels", ...}]}
Concepts are object names ("bottle", "window", ...) and attributes prefixed "attr:" ("attr:white", ...).

  python scripts/build_vg_inventory.py --download --vg-root vg_download \\
         --coco-images coco_download/val2017 --output data/vg_inventory --n 600     # login node, internet
  # then, e.g.:
  python scripts/run_m3_contrast.py --model llava --dataset cocoml:data/vg_inventory:bottle --out runs_m3/llava_vg

Annotation files (Visual Genome 1.2 release): image_data.json.zip, objects.json.zip, attributes.json.zip.
Mirrors tried in order: visualgenome.org/static/data/dataset/ (the URL the HF loader uses),
homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/, and the older ~ranjaykrishna path. If all
fail, put the zips (or the unzipped .json files) into --vg-root by hand.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set

import numpy as np

VG_MIRRORS = ("https://visualgenome.org/static/data/dataset/",
              "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/",
              "https://homes.cs.washington.edu/~ranjaykrishna/visualgenome/data/dataset/")
VG_FILES = ("image_data.json", "objects.json", "attributes.json")
COCO_URLS = ("http://images.cocodataset.org/train2017/", "http://images.cocodataset.org/val2017/")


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
                    available_files: Optional[Set[str]] = None, n_objects: int = 150, n_attributes: int = 100,
                    min_images: int = 16) -> Dict:
    """Pure function (testable; accepts one-pass iterators). Returns {"concepts": [...], "images": [{"file",
    "coco_id", "vg_id", "concepts": set}]} over VG images that are COCO images, restricted to
    ``available_files`` when given (None = every VG-COCO image; missing files are fetched later)."""
    vg2file = {}
    for r in image_data:
        cid = r.get("coco_id")
        if cid is None:
            continue
        fn = f"{int(cid):012d}.jpg"
        if available_files is None or fn in available_files:
            vg2file[int(r.get("image_id", r.get("id")))] = (fn, int(cid))
    per: Dict[int, Set[str]] = {k: set() for k in vg2file}
    for r in objects:
        iid = int(r.get("image_id", r.get("id", -1)))
        if iid in per:
            for o in r.get("objects", []):
                per[iid].update(sys.intern(c) for c in object_names(o))
    for r in attributes:
        iid = int(r.get("image_id", r.get("id", -1)))
        if iid in per:
            for o in r.get("attributes", []):
                for a in o.get("attributes") or []:
                    a = _norm(a)
                    if a:
                        per[iid].add(sys.intern("attr:" + a))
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


def iter_json_array(f, chunk_size: int = 1 << 22) -> Iterator:
    """Yield the elements of a top-level JSON array from a text stream, one at a time (bounded memory).
    Raises ValueError if the stream is not a JSON array or ends early."""
    dec = json.JSONDecoder()
    buf, i, eof = "", 0, False

    def fill():
        nonlocal buf, i, eof
        s = f.read(chunk_size)
        if not s:
            eof = True
        buf, i = buf[i:] + s, 0

    while True:                                         # opening '['
        while i < len(buf) and buf[i].isspace():
            i += 1
        if i < len(buf):
            break
        if eof:
            raise ValueError("empty stream: expected a JSON array")
        fill()
    if buf[i] != "[":
        raise ValueError(f"expected a JSON array, got {buf[i]!r}")
    i += 1
    while True:
        while True:                                     # skip separators
            while i < len(buf) and (buf[i].isspace() or buf[i] == ","):
                i += 1
            if i < len(buf) or eof:
                break
            fill()
        if i >= len(buf):
            raise ValueError("truncated JSON array (no closing ']')")
        if buf[i] == "]":
            return
        try:
            obj, j = dec.raw_decode(buf, i)
        except json.JSONDecodeError:
            if eof:
                raise
            fill()                                      # element spans the chunk boundary
            continue
        if j >= len(buf) and not eof and not isinstance(obj, (dict, list)):
            fill()                                      # a scalar may continue in the next chunk
            continue
        yield obj
        i = j


def open_vg_json(vg_root: Path, name: str):
    """Text stream of a VG annotation file: the unzipped .json if present, else read inside the .zip."""
    plain = vg_root / name
    if plain.exists():
        return open(plain, encoding="utf-8")
    z = vg_root / (name + ".zip")
    if not z.exists():
        raise FileNotFoundError(f"missing {plain} (or {z}); run with --download or place the VG file there")
    zf = zipfile.ZipFile(z)
    members = [m for m in zf.namelist() if m.endswith(name)]
    if not members:
        raise FileNotFoundError(f"{name} not inside {z} (members: {zf.namelist()[:5]})")
    return io.TextIOWrapper(zf.open(members[0]), encoding="utf-8")


def stream_vg(vg_root: Path, name: str) -> Iterator[Dict]:
    with open_vg_json(vg_root, name) as f:
        yield from iter_json_array(f)


def _fetch(urls, dest: Path, timeout: float = 60.0, tries: int = 3) -> str:
    """Download the first URL that works to ``dest`` (atomic: .part then rename). Returns the URL used."""
    import urllib.error
    import urllib.request
    last = None
    for url in urls:
        for t in range(tries):
            tmp = dest.with_name(dest.name + ".part")
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as out:
                    shutil.copyfileobj(r, out, 1 << 20)
                os.replace(tmp, dest)
                return url
            except urllib.error.HTTPError as e:
                last = e
                if e.code == 404:
                    break                               # not at this URL; next one
            except Exception as e:  # noqa: BLE001  (network hiccup: retry)
                last = e
            time.sleep(1.0 + t)
    raise RuntimeError(f"could not download {dest.name} from {list(urls)}: {last}")


def _download(vg_root: Path):
    vg_root.mkdir(parents=True, exist_ok=True)
    for name in VG_FILES:
        if (vg_root / name).exists():
            continue
        z = vg_root / (name + ".zip")
        if z.exists() and zipfile.is_zipfile(z):
            continue
        print(f"[vg] downloading {name}.zip ...", flush=True)
        used = _fetch([m + name + ".zip" for m in VG_MIRRORS], z, timeout=120.0)
        if not zipfile.is_zipfile(z):
            z.unlink()
            raise RuntimeError(f"{used} did not return a zip file")
        print(f"[vg]   {z.stat().st_size / 2**20:.0f} MB from {used}", flush=True)


def materialize(sel: List[Dict], coco: Optional[Path], out_images: Path, cache: Path, fetch: bool,
                symlink: bool = False) -> Dict[str, int]:
    """Put every selected image into ``out_images``: from the local COCO dir, else the fetch cache, else
    download from COCO (train2017, then val2017) into the cache. Re-running resumes."""
    out_images.mkdir(parents=True, exist_ok=True)
    n = {"local": 0, "cached": 0, "fetched": 0}
    for k, im in enumerate(sel):
        fn = im["file"]
        dst = out_images / fn
        if dst.exists():
            n["cached"] += 1
            continue
        src = coco / fn if coco is not None else None
        if src is not None and src.exists():
            n["local"] += 1
        else:
            src = cache / fn
            if src.exists():
                n["cached"] += 1
            elif fetch:
                cache.mkdir(parents=True, exist_ok=True)
                _fetch([u + fn for u in COCO_URLS], src)
                n["fetched"] += 1
                if n["fetched"] % 50 == 0:
                    print(f"[coco] fetched {n['fetched']} images ({k + 1}/{len(sel)})", flush=True)
            else:
                raise FileNotFoundError(f"{fn} is not in {coco} and --no-fetch was given")
        os.symlink(src.resolve(), dst) if symlink else shutil.copy2(src, dst)
    return n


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
    ap.add_argument("--no-fetch", action="store_true",
                    help="use only images already in --coco-images (old behaviour; far fewer positives)")
    ap.add_argument("--fetch-cache", default="coco_download/vg_extra", help="where fetched COCO images are kept")
    ap.add_argument("--min-total", type=int, default=400, help="fail if fewer images (run_m3_contrast: 256 + 144)")
    a = ap.parse_args()
    vg_root = Path(a.vg_root)
    if a.download:
        _download(vg_root)
    for name in VG_FILES:
        if not ((vg_root / name).exists() or (vg_root / (name + ".zip")).exists()):
            sys.exit(f"missing {vg_root / name}(.zip); run with --download or place the VG file there")
    coco = Path(a.coco_images)
    avail = {p.name for p in coco.iterdir() if p.suffix.lower() == ".jpg"} if coco.is_dir() else set()
    if a.no_fetch and not avail:
        sys.exit(f"--no-fetch needs local COCO images, but {coco} has none")
    print(f"[vg] {len(avail)} local COCO images in {coco}; "
          f"{'restricting to them' if a.no_fetch else 'missing selected images will be fetched'}", flush=True)
    print("[vg] streaming VG annotations (image_data, objects, attributes) ...", flush=True)
    t0 = time.time()
    inv = build_inventory(stream_vg(vg_root, "image_data.json"), stream_vg(vg_root, "objects.json"),
                          stream_vg(vg_root, "attributes.json"), avail if a.no_fetch else None,
                          a.n_objects, a.n_attributes, a.min_images)
    beh = _norm(a.behaviour)
    print(f"[vg] {len(inv['images'])} VG-COCO images; {len(inv['concepts'])} concepts "
          f"(>= {a.min_images} positives and negatives)  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    if beh not in inv["concepts"]:
        sys.exit(f"behaviour concept {beh!r} is not in the inventory; frequent objects: {inv['concepts'][:30]}")
    if a.n < a.min_total:
        sys.exit(f"--n {a.n} < --min-total {a.min_total} (run_m3_contrast needs n_eval + n_monitor images)")
    sel = select_balanced(inv, beh, a.n, a.seed)
    out = Path(a.output)
    got = materialize(sel, coco if avail else None, out / "images", Path(a.fetch_cache),
                      fetch=not a.no_fetch, symlink=a.symlink)
    print(f"[coco] images: {got['local']} copied from {coco}, {got['fetched']} downloaded, "
          f"{got['cached']} already present", flush=True)
    cats = inv["concepts"]
    cidx = {c: j for j, c in enumerate(cats)}
    recs = [{"file": im["file"], "coco_id": im["coco_id"], "vg_id": im["vg_id"],
             "labels": sorted(cidx[c] for c in im["concepts"])} for im in sel]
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
