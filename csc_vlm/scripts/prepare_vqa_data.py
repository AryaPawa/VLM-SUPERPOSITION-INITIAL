#!/usr/bin/env python3
"""
prepare_vqa_data.py  --  pre-download the Step-3 benchmarks into HF_HOME (run on a login node WITH internet)

  python scripts/prepare_vqa_data.py            # POPE + GQA testdev_balanced (instructions + images)
  python scripts/prepare_vqa_data.py --check    # offline: load each from the cache and print sizes

Compute nodes can then run with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1.
"""
import argparse
import os
import sys

SETS = [("lmms-lab/POPE", None, "test"),
        ("lmms-lab/GQA", "testdev_balanced_instructions", "testdev"),
        ("lmms-lab/GQA", "testdev_balanced_images", "testdev")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only load from the local cache and report")
    a = ap.parse_args()
    if a.check:                                       # prove the compute-node (offline) path works
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset
    ok = True
    for name, cfg, split in SETS:
        try:
            ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
            print(f"[ok] {name} {cfg or ''} [{split}]: {len(ds)} rows, columns {ds.column_names}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"[FAIL] {name} {cfg or ''} [{split}]: {type(e).__name__}: {e}")
    if ok:
        from csc_vlm.vqa import load_vqa
        for spec in ("pope:hf", "gqa:hf:200"):
            d = load_vqa(spec)
            print(f"[ok] {spec}: {len(d)} yes/no items on {len(set(d.image_ids))} images, "
                  f"yes share {d.labels.mean():.2f}, strata {sorted(set(d.groups))}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
