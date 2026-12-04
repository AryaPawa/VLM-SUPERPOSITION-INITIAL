"""Step 3: Visual Genome inventory builder -- streaming JSON (bounded memory), zip input, image fetching."""
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_vg_inventory as bvi  # noqa: E402


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 64, 1 << 22])
def test_iter_json_array_any_chunking(chunk):
    data = [{"image_id": 1, "objects": [{"names": ["Bottle"], "synsets": ["bottle.n.01"]}]},
            {"image_id": 2, "objects": [], "txt": "café \\u00e9 , ] [ {"},
            [1, 2.5, None, True], 12345, "str", {"nested": {"a": [{"b": -1e-3}]}}]
    for text in (json.dumps(data), json.dumps(data, indent=2), " \n" + json.dumps(data, separators=(",", ":")) + "\n"):
        got = list(bvi.iter_json_array(io.StringIO(text), chunk_size=chunk))
        assert got == data
    assert list(bvi.iter_json_array(io.StringIO("[]"), chunk_size=chunk)) == []


def test_iter_json_array_errors():
    with pytest.raises(ValueError):
        list(bvi.iter_json_array(io.StringIO('{"a": 1}')))
    with pytest.raises(ValueError):
        list(bvi.iter_json_array(io.StringIO('[{"a": 1}, {"b": ')))
    with pytest.raises(ValueError):
        list(bvi.iter_json_array(io.StringIO('[{"a": 1}')))
    with pytest.raises(ValueError):
        list(bvi.iter_json_array(io.StringIO("")))


def _toy_vg(n=80):
    image_data = [{"image_id": 1000 + i, "coco_id": i + 1 if i < 70 else None} for i in range(n)]
    objects = [{"image_id": 1000 + i, "objects": [{"synsets": ["bottle.n.01"]} if i % 2 else {"names": ["Cup"]},
                                                  {"names": ["table"]}]} for i in range(n)]
    attributes = [{"image_id": 1000 + i, "attributes": [{"names": ["cup"], "attributes": ["white" if i % 3 else "red"]}]}
                  for i in range(n)]
    return image_data, objects, attributes


def test_stream_from_zip_and_plain(tmp_path):
    image_data, objects, attributes = _toy_vg()
    for name, obj in (("image_data.json", image_data), ("objects.json", objects)):
        with zipfile.ZipFile(tmp_path / (name + ".zip"), "w") as z:   # VG zips nest no folder, but allow one
            z.writestr("VG_1.2/" + name, json.dumps(obj))
    (tmp_path / "attributes.json").write_text(json.dumps(attributes), encoding="utf-8")
    assert list(bvi.stream_vg(tmp_path, "image_data.json")) == image_data
    assert list(bvi.stream_vg(tmp_path, "objects.json")) == objects
    assert list(bvi.stream_vg(tmp_path, "attributes.json")) == attributes
    with pytest.raises(FileNotFoundError):
        list(bvi.stream_vg(tmp_path, "nope.json"))


def test_build_inventory_all_vs_local():
    image_data, objects, attributes = _toy_vg()
    inv_all = bvi.build_inventory(iter(image_data), iter(objects), iter(attributes), None, min_images=5)
    assert len(inv_all["images"]) == 70                                   # every VG image with a coco_id
    avail = {f"{i + 1:012d}.jpg" for i in range(30)}
    inv_loc = bvi.build_inventory(image_data, objects, attributes, avail, min_images=5)
    assert len(inv_loc["images"]) == 30
    assert set(inv_all["concepts"]) == {"bottle", "cup", "attr:white", "attr:red"}


def test_materialize_local_cache_fetch(tmp_path, monkeypatch):
    coco, cache, out = tmp_path / "coco", tmp_path / "cache", tmp_path / "out"
    coco.mkdir()
    (coco / "000000000001.jpg").write_bytes(b"local")
    cache.mkdir()
    (cache / "000000000002.jpg").write_bytes(b"cached")
    calls = []

    def fake_fetch(urls, dest, **kw):
        calls.append(list(urls))
        dest.write_bytes(b"remote")
        return urls[0]
    monkeypatch.setattr(bvi, "_fetch", fake_fetch)
    sel = [{"file": f"{i:012d}.jpg"} for i in (1, 2, 3)]
    n = bvi.materialize(sel, coco, out, cache, fetch=True)
    assert n == {"local": 1, "cached": 1, "fetched": 1}
    assert calls == [[u + "000000000003.jpg" for u in bvi.COCO_URLS]]          # train2017 first, then val2017
    assert [(out / s["file"]).read_bytes() for s in sel] == [b"local", b"cached", b"remote"]
    assert bvi.materialize(sel, coco, out, cache, fetch=True) == {"local": 0, "cached": 3, "fetched": 0}  # resume
    with pytest.raises(FileNotFoundError):
        bvi.materialize([{"file": "000000000009.jpg"}], coco, tmp_path / "o2", cache, fetch=False)


def test_main_end_to_end_no_fetch(tmp_path):
    """The real CLI on zipped toy annotations + local images, loaded back by the cocoml loader."""
    from PIL import Image
    from csc_vlm.data import load_cocoml
    image_data, objects, attributes = _toy_vg()
    vg = tmp_path / "vg"
    vg.mkdir()
    for name, obj in zip(bvi.VG_FILES, (image_data, objects, attributes)):
        with zipfile.ZipFile(vg / (name + ".zip"), "w") as z:
            z.writestr(name, json.dumps(obj))
    coco = tmp_path / "coco"
    coco.mkdir()
    for i in range(70):
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(coco / f"{i + 1:012d}.jpg")
    out = tmp_path / "inv"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_vg_inventory.py"), "--vg-root", str(vg),
                        "--coco-images", str(coco), "--output", str(out), "--n", "40", "--min-total", "40",
                        "--min-images", "5", "--no-fetch"], capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert meta["n"] == 40 and len(os.listdir(out / "images")) == 40
    imgs, y, Y, cats, files = load_cocoml(f"cocoml:{out}:bottle", per_class=20, seed=0)
    assert len(imgs) == 40 and int(y.sum()) == 20 and "attr:white" in cats
    # --n below --min-total fails before any download
    r2 = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_vg_inventory.py"), "--vg-root", str(vg),
                         "--coco-images", str(coco), "--output", str(tmp_path / "x"), "--n", "40",
                         "--min-images", "5", "--no-fetch"], capture_output=True, text=True, cwd=str(ROOT))
    assert r2.returncode != 0 and "min-total" in (r2.stdout + r2.stderr)


def test_subset_items_keeps_every_split():
    """Pilot subset: whole images with ALL their items, so every POPE split is represented even though
    POPE stores rows split by split."""
    from csc_vlm.vqa import LazyImages, VQAData, subset_items
    imgs = [f"im{j}" for j in range(40)]
    q, y, ids, grp = [], [], [], []
    for sp in ("adversarial", "popular", "random"):                   # POPE order: split-major
        for j, k in enumerate(imgs):
            for t in range(2):
                q.append(f"{sp} q{t} {k}"); y.append((j + t) % 2); ids.append(k); grp.append(sp)
    d = VQAData(LazyImages(ids, lambda k: None), q, np.array(y), ids, grp)
    s = subset_items(d, 60, seed=0)
    per_img = {}
    for k, g in zip(s.image_ids, s.groups):
        per_img.setdefault(k, set()).add(g)
    assert len(s) == 60 and len(per_img) == 10                         # 6 items per image
    assert all(v == {"adversarial", "popular", "random"} for v in per_img.values())
    assert set(per_img) != set(imgs[:10])                              # not just the first images
    assert subset_items(d, 60, seed=0).questions == s.questions        # seeded
    idx = [d.questions.index(x) for x in s.questions]
    assert idx == sorted(idx)                                          # data order kept
    assert subset_items(d, 0) is d and subset_items(d, 10**6) is d


def test_resolve_dtype_uses_capability(monkeypatch):
    """T4 (sm75): torch may report bf16 'supported' via emulation -> we must still pick fp16."""
    import torch
    from csc_vlm.vlm import resolve_dtype
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for cap, want in (((7, 5), torch.float16), ((7, 0), torch.float16), ((8, 0), torch.bfloat16),
                      ((8, 9), torch.bfloat16), ((9, 0), torch.bfloat16)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0, c=cap: c)
        assert resolve_dtype("auto", "cuda") == want
        assert resolve_dtype("auto", "cuda:1") == want
    assert resolve_dtype("auto", "cpu") == torch.float32
    assert resolve_dtype("float16", "cuda") == torch.float16 and resolve_dtype("fp32", "cuda") == torch.float32


def test_run_forward_stops_on_nonfinite():
    from run_vqa_forward import MockYesNo, NonFiniteReads, run_forward

    class NaNAtLowKeep(MockYesNo):
        def collect(self, split, method, keep):
            d = super().collect(split, method, keep)
            if keep < 1.0:
                d = dict(d)
                m = np.array(d["margin"], float)
                m[3] = np.nan
                d["margin"] = m
            return d
    run_forward(MockYesNo(), keeps=(1.0, 0.25), methods=("pool",), B=20, verbose=False)   # clean: no error
    with pytest.raises(NonFiniteReads, match="NON-FINITE"):
        run_forward(NaNAtLowKeep(), keeps=(1.0, 0.25), methods=("pool",), B=20, verbose=False)
