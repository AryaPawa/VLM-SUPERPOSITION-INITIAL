"""
tests/test_m3_contrast.py  --  pipeline v3.3 (learned-vs-frozen compression contrast), CPU only.

    python -m pytest tests/test_m3_contrast.py -v

Checks (tiny random LLaVA from tests/tiny_models.py, no downloads):
  * contiguous positions: the backbone receives position_ids = arange(T') for shortened
    plans, keep=1 is unchanged, the plan is identical to the original-position plan, the
    logits differ from the original-position run (RoPE phases moved), and the pool
    operator reproduces M3's avg_pool2d(kernel=stride) exactly;
  * the M3 -> HF weight map round-trips a fake original-format checkpoint (incl. the
    32000 -> padded-vocab row copy), and refuses missing / extra tensors;
  * expand2square pads with the mean colour and keeps the content;
  * the probe-capacity metric counts decodable concepts and ignores undecodable ones;
  * the cocoml loader and the multi-label builder format;
  * the contrast collector runs end to end on the tiny model and the pairing analysis
    runs on its output;
  * the patch-leaf attack runs with contiguous positions (gradient vs finite difference).
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_models import tiny_llava  # noqa: E402


@pytest.fixture(scope="module")
def handle():
    try:
        return tiny_llava()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"cannot build tiny llava: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
# contiguous positions
# --------------------------------------------------------------------------- #
def _backbone_kwargs(h, inp, method, keep):
    """Observe the position ids the backbone actually uses: the rotary module receives
    (hidden_states, position_ids) AFTER run()'s pre-hook rewrote the kwargs."""
    seen = {}
    rot = getattr(h.text_model, "rotary_emb", None)
    if rot is None:  # pragma: no cover - older layouts
        pytest.skip("no rotary_emb module on the text backbone")

    def pre(m, args, kwargs):
        pid = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        seen["position_ids"] = pid
        x = kwargs.get("x", args[0] if args else None)
        seen["len"] = int(x.shape[1]) if x is not None else None
    hd = rot.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        o = h.compressed_run(inp, method, keep, image_key=3)
    finally:
        hd.remove()
    return o, seen


def test_contiguous_positions_renumber_and_change_logits(handle):
    inp = handle.prepare(3, "Is this a cat?")
    base = handle.compressed_run(inp, "none", 1.0)["logits"]
    handle.positions = "original"
    o_orig, s_orig = _backbone_kwargs(handle, inp, "pool", 0.25)
    handle.positions = "contiguous"
    try:
        o_con, s_con = _backbone_kwargs(handle, inp, "pool", 0.25)
        same = handle.compressed_run(inp, "none", 1.0)["logits"]
        assert float((same - base).abs().max()) < 1e-6          # keep=1 untouched
        T2 = o_con["new_len"]
        assert s_con["len"] == T2 == o_orig["new_len"]
        assert torch.equal(s_con["position_ids"][0].cpu(), torch.arange(T2))
        assert not torch.equal(s_orig["position_ids"][0].cpu(), torch.arange(T2))   # gaps before
        assert torch.equal(o_con["plan"].Wc, o_orig["plan"].Wc)                     # same operator
        assert torch.equal(o_con["plan"].src_index, o_orig["plan"].src_index)
        assert float((o_con["logits"] - o_orig["logits"]).abs().max()) > 1e-5     # RoPE phases moved
        assert torch.isfinite(o_con["logits"]).all()
        # live/frozen plumbing: drop methods run too
        for m in ("drop_norm", "drop_random", "drop_query"):
            r = handle.compressed_run(inp, m, 0.25, image_key=3)
            assert r["plan"].info.get("positions") == "contiguous" and torch.isfinite(r["logits"]).all()
    finally:
        handle.positions = "original"


def test_pool_matches_m3_avg_pool2d(handle):
    """Our pool plan == F.avg_pool2d(kernel=stride=sqrt(N/scale)) on the LM-input grid, as in
    matryoshka-mm/llava/model/llava_arch.py::matryoshka_vis_token_process."""
    from csc_vlm.compression import build_plan
    inp = handle.prepare(2, "x")
    runs = handle.visual_runs(inp)
    _, H, W = runs[0].grid
    n = H * W
    emb = torch.randn(n, 16)
    for keep in (0.25, 1 / 16, 1 / 64):
        plan = build_plan("pool", keep, int(inp["input_ids"].shape[1]), runs, emb)
        ours = plan.Wc @ emb
        pool = int(round(np.sqrt(n / (keep * n))))                     # M3: int(sqrt(HW / scale))
        ref = torch.nn.functional.avg_pool2d(emb.T.reshape(1, 16, H, W), kernel_size=pool, stride=pool)
        ref = ref.reshape(16, -1).T
        assert ours.shape == ref.shape, (keep, ours.shape, ref.shape)
        assert float((ours - ref).abs().max()) < 1e-6
        # M3's token order after pooling is row-major on the pooled grid: same as ours
        assert plan.n_carriers == ref.shape[0]


def test_contiguous_rejects_mrope():
    from csc_vlm.compression import Run, build_plan, update_lm_kwargs
    runs = [Run(list(range(2, 18)), (1, 4, 4))]
    plan = build_plan("pool", 0.25, 20, runs, torch.randn(16, 8))
    plan.info["positions"] = "contiguous"
    with pytest.raises(NotImplementedError):
        update_lm_kwargs(plan, {"position_ids": torch.arange(20).repeat(3, 1, 1)})
    kw = update_lm_kwargs(plan, {"position_ids": torch.arange(20)[None]})
    assert torch.equal(kw["position_ids"][0], torch.arange(plan.new_len))
    assert kw["attention_mask"].shape == (1, plan.new_len)


# --------------------------------------------------------------------------- #
# M3 weight map
# --------------------------------------------------------------------------- #
def _fake_m3_name(hf_key: str) -> str:
    """Inverse of the HF -> original-LLaVA naming, for a fake checkpoint."""
    from csc_vlm.m3 import canonical_hf_key
    c = canonical_hf_key(hf_key)
    assert c is not None, hf_key
    if c.startswith("llm.lm_head."):
        return "lm_head." + c[len("llm.lm_head."):]
    if c.startswith("llm."):
        return "model." + c[len("llm."):]
    if c.startswith("proj."):
        return "model.mm_projector." + c[len("proj."):]
    if c.startswith("vt."):
        return "model.vision_tower.vision_tower.vision_model." + c[len("vt."):]
    raise AssertionError(c)


def _write_fake_ckpt(model, tmp_path, vocab_rows=None, drop=None, extra=None):
    from safetensors.torch import save_file
    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    out = {}
    for k, v in sd.items():
        if drop and k == drop:
            continue
        name = _fake_m3_name(k)
        if vocab_rows is not None and k.endswith(("embed_tokens.weight",)) or (vocab_rows is not None and k == "lm_head.weight"):
            v = v[:vocab_rows].contiguous()
        out[name] = v
    if extra:
        out[extra] = torch.zeros(3)
    keys = sorted(out)
    half = len(keys) // 2
    d = tmp_path / "m3"
    d.mkdir(parents=True)
    save_file({k: out[k] for k in keys[:half]}, str(d / "model-00001-of-00002.safetensors"))
    save_file({k: out[k] for k in keys[half:]}, str(d / "model-00002-of-00002.safetensors"))
    wm = {k: ("model-00001-of-00002.safetensors" if i < half else "model-00002-of-00002.safetensors")
          for i, k in enumerate(keys)}
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}))
    return str(d), sd


def test_m3_key_map_round_trip(handle, tmp_path):
    from csc_vlm.m3 import load_m3_weights_into
    from tiny_models import tiny_llava as build
    src = handle.model
    V = src.config.text_config.vocab_size
    ckpt_dir, sd_src = _write_fake_ckpt(src, tmp_path, vocab_rows=V - 64)   # like 32000 vs 32064
    dst = build(seed=123).model                                             # different random weights
    before = {k: v.clone() for k, v in dst.state_dict().items()}
    rep = load_m3_weights_into(dst, ckpt_dir, strict=True, verbose=False)
    assert rep["unmapped_m3_keys"] == [] and rep["uncovered_hf_params"] == []
    assert rep["n_copied"] == rep["n_mapped"] == len(sd_src)
    sd_dst = dst.state_dict()
    for k, v in sd_src.items():
        if k.endswith("embed_tokens.weight") or k == "lm_head.weight":
            assert torch.equal(sd_dst[k][:V - 64], v[:V - 64])
            assert torch.equal(sd_dst[k][V - 64:], before[k][V - 64:])      # padding rows kept
            assert k in rep["vocab_rows_copied"]
        else:
            assert torch.equal(sd_dst[k], v), k
    assert all(v > 0 for v in rep["max_abs_change"].values())           # weights really changed


def test_m3_key_map_is_strict(handle, tmp_path):
    from csc_vlm.m3 import load_m3_weights_into
    from tiny_models import tiny_llava as build
    d1, _ = _write_fake_ckpt(handle.model, tmp_path / "a", extra="model.mm_projector.4.weight")
    with pytest.raises(RuntimeError, match="unmapped"):
        load_m3_weights_into(build(seed=5).model, d1, strict=True, verbose=False)
    d2, _ = _write_fake_ckpt(handle.model, tmp_path / "b", drop="model.multi_modal_projector.linear_1.bias")
    with pytest.raises(RuntimeError, match="uncovered"):
        load_m3_weights_into(build(seed=6).model, d2, strict=True, verbose=False)


def test_canonical_names_cover_both_transformers_layouts():
    from csc_vlm.m3 import canonical_hf_key, canonical_m3_key
    assert canonical_hf_key("model.language_model.layers.3.mlp.up_proj.weight") == \
        canonical_hf_key("language_model.model.layers.3.mlp.up_proj.weight") == \
        canonical_m3_key("model.layers.3.mlp.up_proj.weight")
    assert canonical_hf_key("lm_head.weight") == canonical_hf_key("language_model.lm_head.weight") == \
        canonical_m3_key("lm_head.weight")
    assert canonical_hf_key("model.multi_modal_projector.linear_2.bias") == canonical_m3_key("model.mm_projector.2.bias")
    assert canonical_hf_key("model.vision_tower.encoder.layers.0.mlp.fc1.weight") == \
        canonical_hf_key("vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight") == \
        canonical_m3_key("model.vision_tower.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight")
    assert canonical_hf_key("something.else") is None


def test_expand2square():
    from PIL import Image
    from csc_vlm.m3 import expand2square, pad_square_transform
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    sq = expand2square(img, (1, 2, 3))
    assert sq.size == (40, 40)
    a = np.asarray(sq)
    assert (a[10:30] == [255, 0, 0]).all() and (a[:10] == [1, 2, 3]).all() and (a[30:] == [1, 2, 3]).all()
    tall = expand2square(Image.new("RGB", (20, 40), (0, 255, 0)), (0, 0, 0))
    assert tall.size == (40, 40) and (np.asarray(tall)[:, 10:30] == [0, 255, 0]).all()

    class P:                      # processor stub with CLIP mean
        class image_processor:
            image_mean = [0.5, 0.25, 0.0]
    t = pad_square_transform(P())
    out = np.asarray(t(img))
    assert out.shape == (40, 40, 3) and tuple(out[0, 0]) == (127, 63, 0)
    assert t(Image.new("RGB", (8, 8))).size == (8, 8)


# --------------------------------------------------------------------------- #
# capacity metric and data
# --------------------------------------------------------------------------- #
def test_capacity_counts_decodable_concepts():
    from csc_vlm.capacity import capacity, eligible_categories, fit_lda_probe
    rng = np.random.default_rng(0)
    n_mon, n_ev, D, C = 120, 200, 30, 6
    Y_mon = (rng.random((n_mon, C)) < 0.5).astype(int)
    Y_ev = (rng.random((n_ev, C)) < 0.5).astype(int)
    W = rng.standard_normal((C, D))
    W[3:] = 0                                              # concepts 3..5 are NOT encoded
    H_mon = (2 * Y_mon - 1) @ W + 0.5 * rng.standard_normal((n_mon, D))
    H_ev = (2 * Y_ev - 1) @ W + 0.5 * rng.standard_normal((n_ev, D))
    assert eligible_categories(Y_mon, Y_ev, 8) == list(range(C))
    c = capacity(H_mon, Y_mon, H_ev, Y_ev, thr=0.75, H0_mon=H_mon, B=50)
    assert c["n_decodable"] == 3 and c["n_eligible"] == C
    assert all(c["auroc"][str(j)] > 0.9 for j in range(3)) and all(c["auroc"][str(j)] < 0.65 for j in range(3, 6))
    assert c["mean_auroc_lo"] <= c["mean_auroc"] <= c["mean_auroc_hi"]
    assert abs(c["mean_auroc_frozen"] - c["mean_auroc"]) < 1e-12     # same monitor reads -> same probes
    w, b = fit_lda_probe(H_mon, Y_mon[:, 0])
    assert np.mean(((H_mon @ w + b) > 0) == (Y_mon[:, 0] == 1)) > 0.95
    assert capacity(H_mon, Y_mon, H_ev, Y_ev, probe="ridge", B=10)["n_decodable"] == 3
    # Woodbury LDA == direct solve on a small problem
    Hc = H_mon.copy(); mu1, mu0 = H_mon[Y_mon[:, 0] == 1].mean(0), H_mon[Y_mon[:, 0] == 0].mean(0)
    Hc[Y_mon[:, 0] == 1] -= mu1; Hc[Y_mon[:, 0] == 0] -= mu0
    S = Hc.T @ Hc / n_mon; lam = 0.1 * np.trace(S) / D + 1e-12
    w_direct = np.linalg.solve(S + lam * np.eye(D), mu1 - mu0)
    assert np.allclose(w, w_direct, rtol=1e-6, atol=1e-8)


def _make_multilabel_dir(tmp_path, n=40, C=5):
    from PIL import Image
    root = tmp_path / "ml"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    recs = []
    for i in range(n):
        fn = f"img{i:03d}.jpg"
        Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(root / "images" / fn)
        labs = sorted(set(int(c) for c in rng.integers(0, C, 2)) | ({0} if i % 2 == 0 else set()))
        if i % 2 == 1 and 0 in labs:
            labs.remove(0)
        recs.append({"file": fn, "labels": labs})
    cats = ["bottle", "cup", "dog", "person", "car"]
    (root / "labels.json").write_text(json.dumps({"categories": cats, "images": recs}))
    return str(root)


def test_cocoml_loader(tmp_path):
    from csc_vlm.data import load_images, load_multilabel, parse_cocoml_spec
    from csc_vlm.stage0 import behaviour_for
    root = _make_multilabel_dir(tmp_path)
    images, Y, cats, files = load_multilabel(root)
    assert len(images) == 40 and Y.shape == (40, 5) and cats[0] == "bottle" and len(files) == 40
    assert Y[:, 0].sum() == 20
    assert parse_cocoml_spec(f"cocoml:{root}:cup") == (root, "cup")
    imgs, y = load_images(f"cocoml:{root}:bottle", per_class=10)
    assert len(imgs) == 20 and y.sum() == 10
    # the contrast's loader returns the SAME images in the SAME order as load_images
    from csc_vlm.data import load_cocoml
    imgs2, y2, Y2, cats2, files2 = load_cocoml(f"cocoml:{root}:bottle", per_class=10, seed=0)
    assert len(imgs2) == 20 and (y2 == y).all() and (Y2[:, 0] == y2).all() and len(files2) == 20
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(imgs, imgs2))
    assert behaviour_for(f"cocoml:{root}:bottle").prompt.startswith("Is there a bottle")
    with pytest.raises(ValueError):
        load_images(f"cocoml:{root}:zebra")


# --------------------------------------------------------------------------- #
# end to end on the tiny model
# --------------------------------------------------------------------------- #
def test_contrast_collector_and_analysis(handle, tmp_path):
    from analyze_m3_contrast import forward_report
    from csc_vlm.m3_contrast import ContrastVLM, run_contrast
    from csc_vlm.stage0 import Stage0Config
    rng = np.random.default_rng(0)
    images = list(range(40))
    Y = (rng.random((40, 4)) < 0.5).astype(int)
    labels = Y[:, 0]
    cfg = Stage0Config(dataset="cocoml:x:bottle", n_eval=24, n_monitor=16, positions="contiguous")
    handle.positions = "contiguous"
    try:
        coll = ContrastVLM(cfg, images, labels, Y, ["bottle", "cup", "dog", "car"], handle=handle,
                           pos_ids=[15, 16], neg_ids=[17, 18], n_tok_sample=4)
        one = coll.one(0, "pool", 0.25)
        assert one["inp_mean"].shape == (handle.hidden,) and one["inp_tok"].shape == (4, handle.hidden)
        assert one["read_tok"].shape == (4, handle.hidden) and "_blk" not in one
        assert one["n_carriers"] == 16 and np.isfinite(one["inp_pr"])
        one1 = coll.one(0, "pool", 1.0)
        assert one1["n_carriers"] == 64 and np.isfinite(one1["inp_tok"]).all()
        R = run_contrast(coll, keeps=(1.0, 0.25, 1 / 16), methods=("pool", "drop_random"), B=20,
                         cap_min_pos=3, verbose=False)
        assert R["methods"] == ["pool", "drop_random"] and len(R["pool"]) == 3
        row = R["pool"][1]
        for k in ("accuracy", "pos_share", "last_auroc_refit", "last_auroc_frozen", "cap_inp_mean_n",
                  "cap_inp_mean_mean", "cap_inp_mean_mean_frozen", "cap_last_mean", "inp_pr", "tok_d_eff_inp",
                  "tok_d_eff_read", "feff_per_carrier_inp", "rho_hat_inp"):
            assert k in row, k
        assert row["n_carriers"] == 16 and R["pool"][2]["n_carriers"] == 4
        assert R["pool"][0]["cap_inp_mean_mean_frozen"] == R["pool"][0]["cap_inp_mean_mean"]
        assert "capacity_retention" in R["summary"]
        # pairing analysis runs on two copies (same images) and reports the gate lines
        R["files"] = [f"{i}.jpg" for i in images]
        txt = forward_report(R, json.loads(json.dumps(R, default=float)))
        assert "G-PACK" in txt and "same image set: True" in txt
    finally:
        handle.positions = "original"


def test_patch_attack_runs_with_contiguous_positions(handle):
    from csc_vlm.attack import AttackCfg, Probe, VLMTarget, attack_image
    from csc_vlm.stage0 import Stage0Config, Stage0VLM
    images = list(range(12)); labels = np.array([i % 2 for i in images])
    cfg = Stage0Config(dataset="hf:microsoft/cats_vs_dogs", n_eval=8, n_monitor=4, positions="contiguous")
    handle.positions = "contiguous"
    try:
        coll = Stage0VLM(cfg, images, labels, handle=handle, pos_ids=[13, 14], neg_ids=[11, 12])
        u = np.random.default_rng(0).standard_normal(handle.hidden); u /= np.linalg.norm(u)
        probe = Probe(u=u, tau=0.0, gap=1.0)
        tgt = VLMTarget(coll, int(coll.eval_idx[0]), "pool", 0.25, "patch", "frozen", probe, probe)
        assert tgt.plan0.info.get("positions") == "contiguous" and tgt.plan0.shortened
        x0 = tgt.zeros()
        e = tgt.evaluate(x0, grad=True, need_gs=True)
        d = torch.randn_like(x0); d /= d.norm(); eps = 1e-3
        bp = tgt.evaluate(eps * d)["b"]; bm = tgt.evaluate(-eps * d)["b"]
        fd = (bp - bm) / (2 * eps); an = float((e["gb"] * d).sum())
        assert abs(fd - an) < 2e-3 * (1 + abs(an)), (fd, an)
        rec = attack_image(tgt, ("free",), AttackCfg(iters=15, patience=5, bisect=4, pgd_check=False))
        assert rec["modes"]["free"]["status"] in ("ok", "failed", "prebroken")
    finally:
        handle.positions = "original"


def test_attack_pairing_recovers_slope_difference():
    """Synthetic attack records with known slopes: vanilla beta_free = +0.1, M3 beta_free = +0.4,
    beta_T: vanilla 0, M3 -0.2 -> the paired difference recovers (+0.3, -0.2)."""
    import math
    from analyze_m3_contrast import _cost_table, _slope_diff, _slopes, attack_report
    from csc_vlm.attack_analysis import rows_of
    rng = np.random.default_rng(0)
    keeps = (1.0, 0.25, 0.0625, 0.015625)

    def make(bf, bT):
        R = {"leaf": "patch", "methods": ["pool"], "modes": ["free", "thr"], "records": [], "images": list(range(40))}
        for i in range(40):
            c_i = math.exp(0.3 * rng.normal())
            for k in keeps:
                free = c_i * k ** bf * math.exp(0.01 * rng.normal())
                thr = free * k ** bT * math.exp(0.01 * rng.normal())
                mk = lambda c: {"status": "ok", "cost": c, "cost_rel": c, "fires": False, "fires_frozen": False}
                R["records"].append({"image": i, "y": i % 2, "method": "none" if k >= 1 else "pool", "keep": k,
                                     "actual_keep": k, "selection": "frozen", "margin0": 1.0,
                                     "lin": {"free": free, "thr": thr}, "modes": {"free": mk(free), "thr": mk(thr)}})
        return R
    Av, Am = make(0.1, 0.0), make(0.4, -0.2)
    tv, tm = _cost_table(rows_of(Av), "pool"), _cost_table(rows_of(Am), "pool")
    sv, sm, sd = _slopes(tv), _slopes(tm), _slope_diff(tv, tm)
    assert abs(sv["log_free"]["slope"] - 0.1) < 0.02 and abs(sm["log_free"]["slope"] - 0.4) < 0.02
    assert abs(sm["log_T"]["slope"] + 0.2) < 0.02 and abs(sv["log_T"]["slope"]) < 0.02
    assert abs(sd["d_log_free"]["slope"] - 0.3) < 0.02 and abs(sd["d_log_T"]["slope"] + 0.2) < 0.02
    assert sd["d_log_T"]["hi"] < 0 and sd["d_log_free"]["lo"] > 0
    txt = attack_report(Av, Am)
    assert "G-SIGN" in txt and "PASS" in txt
