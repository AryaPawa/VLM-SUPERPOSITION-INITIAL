"""
csc_vlm.vqa  --  yes/no VQA benchmarks with per-item questions (Step 2, 2026-12-04)
==================================================================================

Why this exists
---------------
Every earlier run used ONE fixed question per dataset ("Is there a bottle?", "cat or dog?").
Those concepts are easy and scene-driven (a probe 'sees' a fork in any dining scene), and the
monitor read the same property the answer reports. The plan moves to real yes/no benchmarks:

  POPE  (Li et al., 2023; lmms-lab/POPE): 9000 "Is there a <object> in the image?" questions on
        500 COCO val2014 images, three splits of 3000: random, popular, adversarial (absent objects
        that CO-OCCUR with the scene -- this defeats the scene-gist shortcut directly).
  GQA   (Hudson & Manning, 2019; lmms-lab/GQA testdev_balanced): the yes/no subset (verify /
        logical / compare questions about attributes and relations).

Behaviour is unchanged: b = LSE(yes variants) - LSE(no variants) at the answer position, label 1 =
ground-truth "yes". Each item has its own prompt  "<question>\\nAnswer the question using a single
word or phrase."  (the LLaVA-1.5 evaluation prompt).

Specs (paths may be relative or absolute, including Windows paths with a drive letter)
---------------------------------------------
  pope:hf[:<splits>]                    HF lmms-lab/POPE (split 'test'); <splits> = '+'-joined subset of
                                        random, popular, adversarial (default: all three)
  pope:<json_dir>:<image_dir>[:<splits>] original POPE files coco_pope_<split>.json (JSON lines with
                                        question_id, image, text, label) + COCO val2014 images
  gqa:hf[:<max_items>]                  HF lmms-lab/GQA testdev_balanced_instructions (split 'testdev'),
                                        yes/no answers only, images from testdev_balanced_images by
                                        imageId; optionally capped at <max_items> (balanced yes/no)

Split by IMAGE: POPE asks several questions about each image, so the eval / monitor split assigns
whole images to one side; a monitor probe never sees an eval image.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .stage0 import Stage0Config, Stage0VLM

__all__ = ["VQA_PROMPT", "POPE_SPLITS", "VQAData", "LazyImages", "is_vqa_spec", "load_vqa",
           "split_by_image", "subset_items", "YesNoVLM", "build_vqa_collector"]

VQA_PROMPT = "{question}\nAnswer the question using a single word or phrase."
POPE_SPLITS = ("random", "popular", "adversarial")


class LazyImages:
    """Sequence of images decoded on access (9000 POPE items share 500 images; holding them all
    decoded, or caching every processed input, would not fit in memory). A small LRU keeps the
    most recently decoded images by image key."""

    def __init__(self, keys: Sequence[str], loader: Callable[[str], object], cache: int = 16):
        self.keys = list(keys)
        self._loader = loader
        self._cache: "OrderedDict[str, object]" = OrderedDict()
        self._cap = int(cache)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[int(i)]
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        im = self._loader(k)
        self._cache[k] = im
        if len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return im


@dataclass
class VQAData:
    images: LazyImages
    questions: List[str]
    labels: np.ndarray                 # 1 = ground-truth "yes"
    image_ids: List[str]               # image key per item (split unit)
    groups: List[str]                  # stratum per item (POPE split, GQA structural type)
    spec: str = ""
    meta: Dict = field(default_factory=dict)

    def __len__(self):
        return len(self.questions)


def is_vqa_spec(spec: str) -> bool:
    return isinstance(spec, str) and spec.lower().startswith(("pope:", "gqa:"))


def _yn(ans) -> Optional[int]:
    a = str(ans).strip().lower().rstrip(".")
    return 1 if a == "yes" else 0 if a == "no" else None


# --------------------------------------------------------------------------- #
# POPE
# --------------------------------------------------------------------------- #
def _pope_rows_from_records(recs, splits) -> Dict:
    """recs: iterable of dicts with question, answer, category, image_key. Keeps POPE order."""
    out = {"q": [], "y": [], "img": [], "grp": []}
    for r in recs:
        cat = str(r["category"]).strip().lower()
        if cat not in splits:
            continue
        y = _yn(r["answer"])
        if y is None:
            continue
        out["q"].append(str(r["question"]).strip()); out["y"].append(y)
        out["img"].append(str(r["image_key"])); out["grp"].append(cat)
    return out


def _load_pope_hf(splits, loader_kw=None) -> VQAData:
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", split="test", **(loader_kw or {}))
    cols = ds.column_names
    for c in ("question", "answer", "category", "image"):
        if c not in cols:
            raise ValueError(f"lmms-lab/POPE: expected column {c!r}, found {cols}")
    meta_cols = ds.remove_columns(["image"])          # fast access without decoding images
    key_col = "image_source" if "image_source" in cols else None
    first_row: Dict[str, int] = {}
    recs = []
    for i, r in enumerate(meta_cols):
        key = str(r[key_col]) if key_col else f"row{i}"
        first_row.setdefault(key, i)
        recs.append({"question": r["question"], "answer": r["answer"], "category": r["category"],
                     "image_key": key})
    rows = _pope_rows_from_records(recs, splits)

    def load(key):
        return ds[first_row[key]]["image"].convert("RGB")
    return VQAData(LazyImages(rows["img"], load), rows["q"], np.array(rows["y"], int), rows["img"], rows["grp"],
                   meta={"source": "hf:lmms-lab/POPE", "splits": list(splits)})


def _load_pope_local(json_dir, image_dir, splits) -> VQAData:
    from PIL import Image
    recs = []
    for sp in splits:
        path = os.path.join(json_dir, f"coco_pope_{sp}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"POPE file not found: {path}")
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                recs.append({"question": r.get("text", r.get("question")), "answer": r.get("label", r.get("answer")),
                             "category": sp, "image_key": r["image"]})
    rows = _pope_rows_from_records(recs, splits)

    def load(key):
        return Image.open(os.path.join(image_dir, key)).convert("RGB")
    return VQAData(LazyImages(rows["img"], load), rows["q"], np.array(rows["y"], int), rows["img"], rows["grp"],
                   meta={"source": f"local:{json_dir}", "image_dir": image_dir, "splits": list(splits)})


# --------------------------------------------------------------------------- #
# GQA yes/no
# --------------------------------------------------------------------------- #
def _gqa_group(r) -> str:
    t = r.get("types")
    if isinstance(t, dict):
        return str(t.get("structural") or t.get("detailed") or "unknown")
    return "all"


def _load_gqa_hf(max_items: Optional[int], seed: int, loader_kw=None) -> VQAData:
    from datasets import load_dataset
    qs = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev", **(loader_kw or {}))
    ims = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev", **(loader_kw or {}))
    id_col = "id" if "id" in ims.column_names else ims.column_names[0]
    row_of = {str(v): i for i, v in enumerate(ims[id_col])}
    img_key = next((c for c in ("imageId", "image_id", "imageid") if c in qs.column_names), None)
    if img_key is None:
        raise ValueError(f"lmms-lab/GQA instructions: no image id column in {qs.column_names}")
    keep = []
    for i, r in enumerate(qs):
        y = _yn(r["answer"])
        if y is None or str(r[img_key]) not in row_of:
            continue
        keep.append((str(r["question"]).strip(), y, str(r[img_key]), _gqa_group(r)))
    if max_items and len(keep) > max_items:
        rng = np.random.default_rng(seed)
        idx = {c: [i for i, k in enumerate(keep) if k[1] == c] for c in (0, 1)}
        half = max_items // 2
        sel = sorted(list(rng.choice(idx[0], min(half, len(idx[0])), replace=False)) +
                     list(rng.choice(idx[1], min(max_items - half, len(idx[1])), replace=False)))
        keep = [keep[i] for i in sel]

    def load(key):
        return ims[row_of[key]]["image"].convert("RGB")
    return VQAData(LazyImages([k[2] for k in keep], load), [k[0] for k in keep], np.array([k[1] for k in keep], int),
                   [k[2] for k in keep], [k[3] for k in keep], meta={"source": "hf:lmms-lab/GQA testdev_balanced"})


def load_vqa(spec: str, seed: int = 0, loader_kw=None) -> VQAData:
    from .data import split_spec
    parts = split_spec(spec)                     # Windows drive letters stay with their path
    kind = parts[0].lower()
    if kind == "pope":
        hf = len(parts) >= 2 and parts[1] == "hf"
        if not hf and len(parts) < 3:
            raise ValueError("pope spec: pope:hf[:splits] or pope:<json_dir>:<image_dir>[:splits]")
        sp_at = 2 if hf else 3                    # pope:hf[:splits] | pope:<json>:<img>[:splits]
        sp = parts[sp_at] if len(parts) > sp_at else ""
        splits = tuple(sp.split("+")) if sp else POPE_SPLITS
        bad = [x for x in splits if x not in POPE_SPLITS]
        if bad:                                   # validate before touching any file / download
            raise ValueError(f"unknown POPE split(s) {bad}; choose from {POPE_SPLITS}")
        data = _load_pope_hf(splits, loader_kw) if hf else _load_pope_local(parts[1], parts[2], splits)
    elif kind == "gqa":
        if len(parts) < 2 or parts[1] != "hf":
            raise ValueError("gqa spec: gqa:hf[:max_items]")
        data = _load_gqa_hf(int(parts[2]) if len(parts) > 2 and parts[2] else None, seed, loader_kw)
    else:
        raise ValueError(f"not a VQA spec: {spec!r}")
    if len(data) == 0:
        raise ValueError(f"{spec}: no yes/no items")
    data.spec = spec
    return data


def subset_items(data: VQAData, max_items: int, seed: int = 0, min_images: int = 2) -> VQAData:
    """A pilot-sized subset: images in a seeded random order, each with ALL of its items (every POPE
    split / GQA question on it), until ``max_items`` items AND ``min_images`` images are covered (one
    POPE image carries 18 items, and an eval/monitor split needs >= 2 images). Whole images only,
    items stay in data order. (POPE stores rows by split, so taking the first images in data order
    would keep a single split.)"""
    if not max_items or len(data) <= max_items:
        return data
    order = list(dict.fromkeys(data.image_ids))                      # unique images, first-seen order
    perm = np.random.default_rng(seed).permutation(len(order))
    n_of = {}
    for k in data.image_ids:
        n_of[k] = n_of.get(k, 0) + 1
    imgs, total = set(), 0
    for j in perm:
        if total >= max_items and len(imgs) >= min_images:
            break
        imgs.add(order[j])
        total += n_of[order[j]]
    keep_idx = [i for i, k in enumerate(data.image_ids) if k in imgs]
    return VQAData(LazyImages([data.image_ids[i] for i in keep_idx], data.images._loader),
                   [data.questions[i] for i in keep_idx], data.labels[keep_idx],
                   [data.image_ids[i] for i in keep_idx], [data.groups[i] for i in keep_idx],
                   spec=data.spec, meta=dict(data.meta, max_items=int(max_items)))


# --------------------------------------------------------------------------- #
# split by image
# --------------------------------------------------------------------------- #
def split_by_image(image_ids: Sequence[str], n_eval: int, n_mon: int, seed: int):
    """Assign whole images to the monitor split until it holds >= n_mon items, then to eval until it
    holds >= n_eval items (n <= 0 means 'all remaining'). Item indices come back in data order."""
    ids = np.asarray(list(image_ids))
    uniq = list(OrderedDict.fromkeys(ids.tolist()))
    order = np.random.default_rng(seed).permutation(len(uniq))
    by_img: Dict[str, List[int]] = {}
    for i, k in enumerate(ids.tolist()):
        by_img.setdefault(k, []).append(i)
    mon, ev = [], []
    for j in order:
        items = by_img[uniq[j]]
        if len(mon) < n_mon:
            mon.extend(items)
        elif n_eval <= 0 or len(ev) < n_eval:
            ev.extend(items)
        else:
            break
    if not mon or not ev:
        raise ValueError(f"split_by_image: empty split (n_items={len(ids)}, images={len(uniq)})")
    return np.array(sorted(ev), int), np.array(sorted(mon), int)


# --------------------------------------------------------------------------- #
# collector
# --------------------------------------------------------------------------- #
class YesNoVLM(Stage0VLM):
    """Stage0VLM with a per-item question. Everything downstream (Stage-0 metrics, the attack
    targets, the readout analysis) uses ``inputs(i)``, ``labels`` and the eval / monitor indices,
    so it runs unchanged on POPE / GQA. Processed inputs are kept in a small LRU (not all items)."""

    def __init__(self, cfg: Stage0Config, data: VQAData, handle=None, pos_ids=None, neg_ids=None,
                 input_cache: int = 64):
        super().__init__(cfg, data.images, data.labels, handle=handle, pos_ids=pos_ids, neg_ids=neg_ids)
        self.data = data
        self.questions = list(data.questions)
        self.groups = np.asarray(data.groups)
        self.image_ids = list(data.image_ids)
        self.eval_idx, self.mon_idx = split_by_image(self.image_ids, cfg.n_eval, cfg.n_monitor, cfg.seed)
        self._inp_cache = OrderedDict()
        self._inp_cap = int(input_cache)

    def prompt(self, i: int) -> str:
        return VQA_PROMPT.format(question=self.questions[int(i)])

    def inputs(self, i: int) -> Dict:
        import torch
        i = int(i)
        if i in self._inp_cache:
            self._inp_cache.move_to_end(i)
        else:
            inp = self.h.prepare(self.images[i], self.prompt(i))
            self._inp_cache[i] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in inp.items()}
            if len(self._inp_cache) > self._inp_cap:
                self._inp_cache.popitem(last=False)
        return {k: (v.to(self.h.device) if torch.is_tensor(v) else v) for k, v in self._inp_cache[i].items()}

    def describe(self) -> Dict:
        d = super().describe()
        grp_ev = self.groups[self.eval_idx]
        d.update({"kind": "vlm-yesno-vqa-v1", "prompt": VQA_PROMPT, "vqa_meta": self.data.meta,
                  "n_items": int(len(self.questions)), "n_images": int(len(set(self.image_ids))),
                  "eval_groups": {g: int((grp_ev == g).sum()) for g in sorted(set(grp_ev.tolist()))},
                  "split": "by_image"})
        return d


def build_vqa_collector(spec: str, cfg: Stage0Config, handle=None, seed: int = 0, loader_kw=None,
                        **kw) -> YesNoVLM:
    return YesNoVLM(cfg, load_vqa(spec, seed=seed, loader_kw=loader_kw), handle=handle, **kw)
