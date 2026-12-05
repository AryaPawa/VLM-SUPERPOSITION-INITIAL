"""Step 3: the Hugging Face loaders (pope:hf, gqa:hf) on in-memory datasets with the EXACT schemas seen
on Kaggle (2026-12-04 log). load_dataset is monkeypatched, so no network is needed."""
import os
import sys

import numpy as np
import pytest

datasets = pytest.importorskip("datasets")
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

SPLITS = ("adversarial", "popular", "random")


def _img(i):
    return Image.fromarray(np.full((12, 16, 3), i % 255, np.uint8))


def fake_pope(n_img=10):
    """lmms-lab/POPE test: ['id','question_id','question','answer','image_source','image','category'], rows
    stored split by split (adversarial first, as in the HF viewer); same images in every split."""
    rows = {k: [] for k in ("id", "question_id", "question", "answer", "image_source", "image", "category")}
    r = 0
    for sp in SPLITS:
        for j in range(n_img):
            for t in range(2):
                rows["id"].append(str(r)); rows["question_id"].append(str(r + 1))
                rows["question"].append(f"Is there a thing{t} in the image?")
                rows["answer"].append("yes" if (j + t) % 2 else "no")
                rows["image_source"].append(f"COCO_val2014_{j:012d}")
                rows["image"].append(_img(j)); rows["category"].append(sp)
                r += 1
    return datasets.Dataset.from_dict(rows, features=datasets.Features({
        **{k: datasets.Value("string") for k in rows if k != "image"}, "image": datasets.Image()}))


def fake_gqa():
    """lmms-lab/GQA testdev_balanced_instructions + testdev_balanced_images (columns as on Kaggle)."""
    q = {"id": [], "imageId": [], "question": [], "answer": [], "fullAnswer": [], "isBalanced": [],
         "groups": [], "entailed": [], "equivalent": [], "types": [], "annotations": [], "semantic": [],
         "semanticStr": []}
    answers = ["yes", "no", "left", "red", "Yes", "no."]
    for i in range(36):
        a = answers[i % len(answers)]
        q["id"].append(f"q{i}"); q["imageId"].append(f"n{i % 6}" if i < 34 else "missing_image")
        q["question"].append(f"Is the cup on the table {i}?"); q["answer"].append(a)
        q["fullAnswer"].append(f"{a}."); q["isBalanced"].append(True)
        q["groups"].append({"global": None, "local": "10c-cup"}); q["entailed"].append(["x"])
        q["equivalent"].append(["y"])
        q["types"].append({"structural": "verify" if i % 2 else "logical", "semantic": "rel", "detailed": "relS"})
        q["annotations"].append({"answer": {}, "question": {}, "fullAnswer": {}}); q["semantic"].append([])
        q["semanticStr"].append("select: cup")
    ims = datasets.Dataset.from_dict({"id": [f"n{k}" for k in range(6)], "image": [_img(k) for k in range(6)]},
                                     features=datasets.Features({"id": datasets.Value("string"),
                                                                 "image": datasets.Image()}))
    return datasets.Dataset.from_list([{k: q[k][i] for k in q} for i in range(36)]), ims


@pytest.fixture
def fake_hub(monkeypatch):
    pope = fake_pope()
    gq, gi = fake_gqa()
    calls = []

    def load_dataset(name, config=None, split=None, **kw):
        calls.append((name, config, split))
        if name == "lmms-lab/POPE" and split == "test":
            return pope
        if name == "lmms-lab/GQA" and split == "testdev":
            return {"testdev_balanced_instructions": gq, "testdev_balanced_images": gi}[config]
        raise AssertionError(f"unexpected load_dataset({name!r}, {config!r}, split={split!r})")
    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    return calls


def test_pope_hf_specs(fake_hub):
    from csc_vlm.vqa import load_vqa, split_by_image, subset_items
    d = load_vqa("pope:hf")                                   # the spec that crashed on Kaggle
    assert len(d) == 60 and sorted(set(d.groups)) == list(SPLITS)
    assert d.labels.mean() == 0.5 and len(set(d.image_ids)) == 10
    im = d.images[0]
    assert im.mode == "RGB" and im.size == (16, 12)
    a = load_vqa("pope:hf:adversarial")
    assert len(a) == 20 and set(a.groups) == {"adversarial"}
    assert len(load_vqa("pope:hf:random+popular")) == 40
    with pytest.raises(ValueError, match="bogus"):
        load_vqa("pope:hf:bogus")
    ev, mon = split_by_image(d.image_ids, 0, 24, seed=0)
    assert not set(np.asarray(d.image_ids)[ev]) & set(np.asarray(d.image_ids)[mon])
    s = subset_items(d, 18, seed=0)
    assert set(s.groups) == set(SPLITS)


def test_gqa_hf_spec(fake_hub):
    from csc_vlm.vqa import load_vqa
    g = load_vqa("gqa:hf")
    # yes/no only ("Yes" and "no." normalise), and questions whose image is missing are dropped
    assert len(g) == 22 and set(g.labels.tolist()) == {0, 1}
    assert set(g.groups) <= {"verify", "logical"} and g.images[0].mode == "RGB"
    g8 = load_vqa("gqa:hf:8")
    assert len(g8) == 8 and int(g8.labels.sum()) == 4


def test_prepare_vqa_data_check(fake_hub, monkeypatch, capsys):
    """The exact script that failed on Kaggle (IndexError in load_vqa('pope:hf'))."""
    import prepare_vqa_data
    monkeypatch.setattr(sys, "argv", ["prepare_vqa_data.py", "--check"])
    with pytest.raises(SystemExit) as e:
        prepare_vqa_data.main()
    out = capsys.readouterr().out
    assert e.value.code == 0, out
    assert "[ok] pope:hf: 60 yes/no items on 10 images" in out and "[ok] gqa:hf:200" in out


def test_preflight_subset_has_enough_images(fake_hub):
    """Kaggle pilot 2026-12-05: preflight took max(4, n=8) items -> ONE POPE image (18 items) -> empty
    eval/monitor split. subset_items now also requires min_images."""
    from csc_vlm.vqa import load_vqa, split_by_image, subset_items
    d = load_vqa("pope:hf")                     # 6 items per image here (2 per split); real POPE has 18
    one = subset_items(d, 4, seed=0, min_images=1)
    assert len(set(one.image_ids)) == 1         # the failing case, reproduced
    with pytest.raises(ValueError, match="empty split"):
        split_by_image(one.image_ids, 0, 2, 0)
    s = subset_items(d, 4, seed=0, min_images=3)  # what preflight now asks for
    assert len(set(s.image_ids)) == 3 and set(s.groups) == set(SPLITS)
    ev, mon = split_by_image(s.image_ids, 0, 2, 0)   # preflight's Stage0Config(n_eval=0, n_monitor=2)
    assert len(ev) > 0 and len(mon) > 0


def test_assert_on_gpus_catches_offload():
    """device_map='auto' on a 15 GB T4 left part of LLaVA on CPU (meta params) -> M3 copy crashed."""
    import torch
    from csc_vlm.vlm import ModelOffloadedError, assert_on_gpus

    class M(torch.nn.Module):
        def __init__(self, meta=False):
            super().__init__()
            self.a = torch.nn.Linear(2, 2)
            self.b = torch.nn.Linear(2, 2, device="meta" if meta else "cpu")
    ok = M()
    ok.hf_device_map = {"a": 0, "b": 1}
    assert_on_gpus(ok)
    off = M()
    off.hf_device_map = {"a": 0, "b": "cpu"}
    with pytest.raises(ModelOffloadedError, match="OFFLOADED"):
        assert_on_gpus(off)
    with pytest.raises(ModelOffloadedError, match="b.weight"):
        assert_on_gpus(M(meta=True))
    assert_on_gpus(M())                          # no device map at all (single device / CPU): fine


def test_preflight_end_to_end_on_tiny_model(fake_hub, monkeypatch, tmp_path):
    """Run scripts/preflight.py main() on POPE (fake hub) with the tiny CPU LLaVA. The tiny model is
    random, so accuracy may fail; what is tested is that the whole script runs and that the accuracy
    sample spans >= 6 images and all 3 POPE splits (Kaggle 2026-12-05: 12 adversarial items, 2 images)."""
    import json as _json
    from tiny_models import tiny_llava
    import preflight
    from csc_vlm import vlm
    monkeypatch.setattr(vlm.VLMHandle, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_llava()))
    out = tmp_path / "pf"
    monkeypatch.setattr(sys, "argv", ["preflight.py", "--model", "llava", "--dataset", "pope:hf", "--device", "cpu",
                                      "--dtype", "float32", "--out", str(out)])
    try:
        preflight.main()
    except SystemExit:
        pass
    rep = _json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    by = rep["info"]["accuracy_by_group"]
    assert set(by) == set(SPLITS)
    assert sum(int(v.split("n=")[1].rstrip(")")) for v in by.values()) == 36
    assert "accuracy_keep1" in rep["checks"] and "36 items" in rep["checks"]["accuracy_keep1"]["detail"]


def _pr_svd(X):
    """The original SVD definition (reference)."""
    X = np.asarray(X, float)
    if X.shape[0] < 2:
        return 1.0
    s = np.linalg.svd(X - X.mean(0, keepdims=True), compute_uv=False)
    ev = s ** 2
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if ev.sum() > 0 else 1.0


@pytest.mark.parametrize("shape", [(576, 64), (36, 256), (5, 3), (2, 10), (300, 300)])
def test_participation_ratio_gram_equals_svd(shape):
    """0009: PR from the Gram matrix (trace^2 / ||G||_F^2) == the SVD definition, numpy and torch (GPU path)."""
    import torch
    from csc_vlm.stage0 import participation_ratio, participation_ratio_torch
    rng = np.random.default_rng(sum(shape))
    k, d = shape
    for X in (rng.standard_normal((k, d)) @ np.diag(np.linspace(0.05, 4, d)),       # anisotropic
              rng.standard_normal((k, 3)) @ rng.standard_normal((3, d)) + 7.0,        # rank 3 + offset
              np.ones((k, d))):                                                        # constant rows
        ref = _pr_svd(X)
        assert participation_ratio(X) == pytest.approx(ref, rel=1e-9, abs=1e-9)
        assert participation_ratio_torch(torch.tensor(X, dtype=torch.float32)) == pytest.approx(ref, rel=1e-5, abs=1e-6)
        assert participation_ratio_torch(torch.tensor(X, dtype=torch.float64)) == pytest.approx(ref, rel=1e-9, abs=1e-9)
