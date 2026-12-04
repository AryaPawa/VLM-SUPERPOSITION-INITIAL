"""Step 2 (2026-12-04): yes/no VQA loaders + per-item collector, readout metrics, agree / hal attack modes,
packing geometry on carrier blocks, Visual Genome inventory builder."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)


# --------------------------------------------------------------------------- #
# VQA data
# --------------------------------------------------------------------------- #
def _pope_fixture(tmp_path, n_img=6):
    from PIL import Image
    jd, idir = tmp_path / "pope", tmp_path / "img"
    jd.mkdir(); idir.mkdir()
    for i in range(n_img):
        Image.fromarray(np.full((8, 8, 3), 20 * i, np.uint8)).save(idir / f"im{i}.jpg")
    for sp in ("random", "popular", "adversarial"):
        with open(jd / f"coco_pope_{sp}.json", "w") as f:
            for i in range(n_img):
                for j, obj in enumerate(("cup", "dog")):
                    f.write(json.dumps({"question_id": f"{sp}{i}{j}", "image": f"im{i}.jpg",
                                        "text": f"Is there a {obj} {sp} {i} in the image?",
                                        "label": "yes" if (i + j) % 2 == 0 else "no"}) + "\n")
    return str(jd), str(idir)


def test_pope_local_loader_and_split_by_image(tmp_path):
    from csc_vlm.vqa import load_vqa, split_by_image
    jd, idir = _pope_fixture(tmp_path)
    d = load_vqa(f"pope:{jd}:{idir}")
    assert len(d) == 36 and set(d.groups) == {"random", "popular", "adversarial"}
    assert d.labels.sum() == 18 and d.images[0].size == (8, 8)
    d2 = load_vqa(f"pope:{jd}:{idir}:adversarial")
    assert len(d2) == 12 and set(d2.groups) == {"adversarial"}
    ev, mon = split_by_image(d.image_ids, n_eval=0, n_mon=10, seed=0)
    assert len(set(ev) & set(mon)) == 0 and len(ev) + len(mon) == 36
    img_ev = {d.image_ids[i] for i in ev}; img_mon = {d.image_ids[i] for i in mon}
    assert not (img_ev & img_mon)                                   # no image on both sides
    assert len(mon) >= 10
    with pytest.raises(ValueError):
        load_vqa(f"pope:{jd}:{idir}:bogus")


def test_lazy_images_lru():
    from csc_vlm.vqa import LazyImages
    calls = []
    L = LazyImages(["a", "b", "a", "c", "d"], lambda k: calls.append(k) or k.upper(), cache=2)
    assert [L[i] for i in range(5)] == ["A", "B", "A", "C", "D"] and calls == ["a", "b", "c", "d"]


def test_behaviour_for_vqa_specs():
    from csc_vlm.stage0 import behaviour_for
    from csc_vlm.vqa import VQA_PROMPT
    for spec in ("pope:hf", "gqa:hf:100"):
        b = behaviour_for(spec)
        assert b.pos_words == ["yes"] and b.neg_words == ["no"] and b.prompt == VQA_PROMPT


# --------------------------------------------------------------------------- #
# tiny-model integration: per-item prompts, agree / hal attack modes
# --------------------------------------------------------------------------- #
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def handle():
    from tiny_models import tiny_llava
    return tiny_llava()


def _yesno_coll(handle, n_img=24, q_per_img=2, n_eval=0, n_mon=16):
    from csc_vlm.stage0 import Stage0Config
    from csc_vlm.vqa import LazyImages, VQAData, YesNoVLM
    keys = [str(i) for i in range(n_img) for _ in range(q_per_img)]
    qs = [f"{chr(65 + (i % 26))}{j}x Is there an object {i}-{j}?" for i in range(n_img) for j in range(q_per_img)]
    labels = np.array([(i + j) % 2 for i in range(n_img) for j in range(q_per_img)])
    data = VQAData(LazyImages(keys, lambda k: int(k)), qs, labels, keys, ["random", "adversarial"] * (len(qs) // 2),
                   spec="pope:test")
    cfg = Stage0Config(dataset="pope:test", n_eval=n_eval, n_monitor=n_mon)
    return YesNoVLM(cfg, data, handle=handle, pos_ids=[15, 16], neg_ids=[17, 18])


def test_yesno_collector_uses_per_item_prompts(handle):
    coll = _yesno_coll(handle)
    a, b = coll.inputs(0), coll.inputs(1)                 # same image, different question
    assert torch.equal(a["pixel_values"], b["pixel_values"])
    assert not torch.equal(a["input_ids"], b["input_ids"])
    assert coll.prompt(0).endswith("Answer the question using a single word or phrase.")
    assert not set(coll.eval_idx) & set(coll.mon_idx)
    d = coll.describe()
    assert d["split"] == "by_image" and d["n_items"] == 48
    pack = coll.collect("eval", "pool", 0.25)
    assert pack["last"].shape[0] == len(coll.eval_idx) and pack["ok"].all()


def test_agree_and_hal_modes_end_to_end(handle, tmp_path):
    from csc_vlm.attack import AttackCfg, run_attacks
    from csc_vlm.attack_analysis import analyze_attack, format_attack
    from csc_vlm.attack_diagnostics import analyze_directions, format_directions
    coll = _yesno_coll(handle, n_img=30, n_mon=30)
    R = run_attacks(coll, leaf="patch", keeps=(1.0, 0.5), methods=("pool",), selections=("frozen",),
                    modes=("free", "thr", "agree", "hal"), n_images=4,
                    cfg=AttackCfg(iters=15, bisect=6, patience=4, pgd_steps=4),
                    out_path=str(tmp_path / "a.json"), verbose=False)
    assert R["complete"] and "hal|none@1.0" in R["probes"] and "hal|pool@0.5" in R["probes"]
    recs = [r for r in R["records"] if "modes" in r]
    assert len(recs) == 8 and not [r for r in R["records"] if "error" in r]
    n_ok = 0
    for r in recs:
        assert "s0_hal" in r and "hal" in r["lin"] and "agree" in r["lin"]
        t = -(2 * r["y"] - 1)
        for m, mr in r["modes"].items():
            assert mr["status"] in ("ok", "prebroken", "prefired", "failed")
            if mr["status"] != "ok":
                continue
            n_ok += 1
            assert t * mr["b_final"] > 0                     # answer is the target (verified)
            if m == "agree":
                assert mr["fires"]                           # probe reads the target class too
            if m == "hal":
                assert not mr["fires_hal"]                   # hallucination monitor silent
            if m == "thr":
                assert not mr["fires"]
            if m in ("agree", "hal", "thr") and r["modes"]["free"]["status"] == "ok":
                assert mr["cost"] >= r["modes"]["free"]["cost"] * 0.5   # sanity (optimiser noise allowed)
        assert r["modes"]["agree"]["status"] != "prefired"   # agree never prefires
    assert n_ok > 0
    S = analyze_attack(R)
    assert isinstance(format_attack(S), str)
    D = analyze_directions(R)
    assert "clean_fire_hal" in D["per_direction"]["pool|frozen"]["1"].get("y=0", D["per_direction"]["pool|frozen"]["1"].get("y=1"))
    assert isinstance(format_directions(D), str)


def test_monitor_spec_orientations():
    from csc_vlm.attack import LinearTarget, monitor_spec
    for y in (0, 1):
        tg = LinearTarget(np.ones(3), np.ones(3), 1.0, 1.0, y, vh=np.ones(3), tau_h=0.5)
        sg = 2 * y - 1
        assert monitor_spec(tg, "thr")["orient"] == sg and monitor_spec(tg, "thr")["prefire"]
        assert monitor_spec(tg, "agree")["orient"] == -sg and not monitor_spec(tg, "agree")["prefire"]
        h = monitor_spec(tg, "hal")
        assert h["orient"] == -1 and h["s_key"] == "s_hal" and h["tau"] == 0.5
    with pytest.raises(ValueError):
        monitor_spec(LinearTarget(np.ones(3), np.ones(3), 1.0, 1.0, 1), "hal")


def test_agree_and_hal_closed_form_linear():
    from csc_vlm.attack import AttackCfg, LinearTarget, attack_image
    rng = np.random.default_rng(7)
    n = 0
    for _ in range(12):
        D = 16
        w = rng.normal(size=D); v = rng.normal(size=D) + rng.uniform(-1, 1) * w
        vh = rng.normal(size=D)
        y = int(rng.integers(0, 2)); t, sg = -(2 * y - 1), 2 * y - 1
        tg = LinearTarget(w, v, -t * rng.uniform(0.5, 3), sg * rng.uniform(0.2, 2), y, vh=vh,
                          sh0=-rng.uniform(0.2, 2), tau_h=0.0)
        rec = attack_image(tg, ("free", "agree", "hal"), AttackCfg())
        for m in ("agree", "hal"):
            r = rec["modes"][m]
            assert r["status"] == "ok"
            assert -1e-6 <= r["cost"] / rec["lin"][m] - 1 < 3e-3
            assert r["cost"] >= rec["modes"]["free"]["cost"] * (1 - 1e-4)
            n += 1
    assert n == 24


# --------------------------------------------------------------------------- #
# readout metrics
# --------------------------------------------------------------------------- #
def test_model_free_threshold_and_readout_self_check():
    from csc_vlm.readout import model_free_threshold
    mf = model_free_threshold(np.array([3.0, 0.0, 2.0, 1.0]), np.array([1.0, -1.0, 1.0, -1.0]))
    assert mf["c"] == 1.5 and mf["agreement"] == 1.0
    mf2 = model_free_threshold(np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0]))
    assert mf2["agreement"] == 1.0 and mf2["c"] < 0.0                  # all "yes": threshold below every s
    from run_vqa_forward import self_check
    assert self_check()


# --------------------------------------------------------------------------- #
# packing geometry
# --------------------------------------------------------------------------- #
def _planted(rng, shared, n=600, C=8, d=60):
    Y = (rng.random((n, C)) < 0.4).astype(int)
    if shared:
        A = rng.normal(size=(C, 2)) @ rng.normal(size=(2, d))
    else:
        A = np.linalg.qr(rng.normal(size=(d, C)))[0].T * 3
    return (2 * Y - 1) @ A + rng.normal(size=(n, d)), Y


def test_concept_geometry_detects_shared_directions():
    from csc_vlm.packing import concept_geometry
    rng = np.random.default_rng(0)
    Xo, Yo = _planted(rng, False)
    Xs, Ys = _planted(rng, True)
    go = concept_geometry(Xo[:300], Yo[:300], Xo[300:], Yo[300:], cats=range(8), thr=0.6)
    gs = concept_geometry(Xs[:300], Ys[:300], Xs[300:], Ys[300:], cats=range(8), thr=0.6)
    assert go["n_decodable"] == 8 and go["packing_ratio"] > 0.9 and go["interference"] < 0.1
    assert gs["interference"] > go["interference"] + 0.15 and gs["packing_ratio"] < 0.75
    assert abs(go["label_overlap"] - gs["label_overlap"]) < 0.1        # labels independent in both


def test_geometry_contrast_sign_and_projector():
    from csc_vlm.packing import TokenProjector, concept_geometry, geometry_contrast
    rng = np.random.default_rng(1)
    Xo, Y = _planted(rng, False)
    A = rng.normal(size=(8, 2)) @ rng.normal(size=(2, 60))
    Xs = (2 * Y - 1) @ A + rng.normal(size=Xo.shape)                  # same labels, packed geometry
    g = lambda X: concept_geometry(X[:300], Y[:300], X[300:], Y[300:], cats=range(8), thr=0.55)
    van1, vank, m31, m3k = g(Xo), g(Xo), g(Xo), g(Xs)                  # M3 packs at low keep, vanilla does not
    gc = geometry_contrast(van1, vank, m31, m3k, B=300)
    assert gc["est"] > 0.15 and gc["lo"] > 0
    P = TokenProjector(16, 4, seed=1)
    x = P(rng.normal(size=(3, 16)))
    assert x.shape == (12,) and x.dtype == np.float32
    with pytest.raises(ValueError):
        P(rng.normal(size=(3, 15)))


def test_contrast_collector_block_geometry(handle):
    from csc_vlm.m3_contrast import ContrastVLM, run_contrast
    from csc_vlm.stage0 import Stage0Config
    rng = np.random.default_rng(0)
    images = list(range(40))
    Y = (rng.random((40, 4)) < 0.5).astype(int)
    cfg = Stage0Config(dataset="cocoml:x:bottle", n_eval=24, n_monitor=16, positions="contiguous")
    old = handle.positions
    handle.positions = "contiguous"
    try:
        coll = ContrastVLM(cfg, images, Y[:, 0], Y, ["bottle", "cup", "dog", "car"], handle=handle,
                           pos_ids=[15, 16], neg_ids=[17, 18], n_tok_sample=4, block_proj=8)
        one = coll.one(0, "pool", 0.25)
        assert one["inp_blk"].shape == (16 * 8,) and one["read_blk"].shape == (16 * 8,)
        R = run_contrast(coll, keeps=(1.0, 0.25), methods=("pool",), B=20, cap_min_pos=3, cap_thr=0.0,
                         verbose=False)
        g = R["geometry"]["pool"]["0.25"]
        assert set(g) == {"inp_blk", "read_blk", "span", "last"}
        assert g["inp_blk"]["dim"] == 16 * 8 and R["geometry"]["pool"]["1"]["inp_blk"]["dim"] == 64 * 8
        assert "geo_inp_blk_interference" in R["pool"][1]
    finally:
        handle.positions = old


# --------------------------------------------------------------------------- #
# Visual Genome inventory
# --------------------------------------------------------------------------- #
def test_vg_inventory_builder():
    from build_vg_inventory import build_inventory, object_names, select_balanced
    assert object_names({"synsets": ["bottle.n.01"], "names": ["Bottles"]}) == ["bottle"]
    assert object_names({"names": ["Wine Glass"]}) == ["wine glass"]
    n = 60
    image_data = [{"image_id": 1000 + i, "coco_id": i + 1 if i < 50 else None} for i in range(n)]
    avail = {f"{i + 1:012d}.jpg" for i in range(45)}                    # COCO files present for 45 of them
    objects = [{"image_id": 1000 + i, "objects": [{"synsets": ["bottle.n.01"]} if i % 2 else {"names": ["Cup"]},
                                                   {"names": ["table"]}]} for i in range(n)]
    attributes = [{"image_id": 1000 + i, "attributes": [{"names": ["cup"], "attributes": ["White " if i % 3 else "red"]}]}
                  for i in range(n)]
    inv = build_inventory(image_data, objects, attributes, avail, min_images=5)
    assert len(inv["images"]) == 45
    assert set(inv["concepts"]) == {"bottle", "cup", "attr:white", "attr:red"}   # 'table' is in every image
    sel = select_balanced(inv, "bottle", 20, seed=0)
    assert len(sel) == 20 and sum("bottle" in s["concepts"] for s in sel) == 10
    with pytest.raises(ValueError):
        select_balanced(inv, "bottle", 200, seed=0)


def test_vqa_forward_runner_on_tiny_model(handle, tmp_path):
    """run_forward + readout + analyzer on a real (tiny) model through the per-item collector."""
    from analyze_vqa_forward import gates, table
    from run_vqa_forward import _jsonable, run_forward
    coll = _yesno_coll(handle, n_img=40, n_mon=30)
    R = run_forward(coll, keeps=(1.0, 0.5), methods=("pool",), B=30, save_reads_dir=str(tmp_path), verbose=False)
    c = R["cells"]["pool"]["0.5"]
    for k in ("accuracy", "answer_pos", "base_pos", "answer_auroc", "readout_gap_refit", "concept", "hallucination",
              "strata", "items", "drift_frozen", "stage0"):
        assert k in c, k
    assert set(c["strata"]) <= {"random", "adversarial"}
    assert len(c["items"]["ids"]) == c["n"] == len(coll.eval_idx)
    assert os.path.exists(tmp_path / "reads_pool_0.5.npz")
    z = np.load(tmp_path / "reads_pool_0.5.npz")
    assert z["ev_last"].dtype == np.float16 and z["ev_last"].shape[0] == len(coll.eval_idx)
    R2 = json.loads(json.dumps(R, default=_jsonable))              # serialisable
    txt = table(R2, "tiny")
    g, res = gates([("tiny", R2)])
    assert "G3-a" in g and isinstance(txt, str) and set(res) == {"G3-a", "G3-b", "G3-c", "G3-d", "G3-e"}
