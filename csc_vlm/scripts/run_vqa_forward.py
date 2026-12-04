#!/usr/bin/env python3
"""
run_vqa_forward.py  --  Step-3 forward-only job on yes/no VQA benchmarks (written in Step 2, 2026-12-04)

ONE model per call; run it for vanilla LLaVA-1.5-7B, LLaVA-M3 and Qwen2.5-VL-3B, then compare with
scripts/analyze_vqa_forward.py. Measures per (method, keep): accuracy, yes-share, answer AUROC,
concept probes (class-mean tripwire + whitened LDA; refit and frozen), one-sided disagreement,
decision point d* (OLS and model-free; refit and frozen axes), hallucination monitor vs the
confidence baseline -- overall and per stratum (POPE split / GQA type). See csc_vlm/readout.py.

  python scripts/run_vqa_forward.py --self-check                     # CPU, planted effects, no torch
  python scripts/run_vqa_forward.py --model llava    --dataset pope:hf --positions contiguous --pad-square \\
         --out runs_vqa/llava_pope
  python scripts/run_vqa_forward.py --model llava-m3 --dataset pope:hf --positions contiguous --pad-square \\
         --out runs_vqa/llava-m3_pope
  python scripts/run_vqa_forward.py --model qwen-3b  --dataset pope:hf --out runs_vqa/qwen-3b_pope

Defaults: methods pool, drop_random; keeps 1, 1/4, 1/16, 1/64; monitor = 1500 items (whole images),
eval = every remaining item (n_eval 0). --max-items caps the dataset (pilot). With --save-reads the
last-token reads of every cell are saved (float16 .npz) so probes can be refit offline without a GPU.
Outputs: vqa_forward.json (+ reads_<method>_<keep>.npz).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from csc_vlm._io import utf8_stdio  # noqa: E402
utf8_stdio()
from csc_vlm.readout import model_free_threshold, paired_drift, readout_metrics  # noqa: E402
from csc_vlm.stage0 import keep_metrics  # noqa: E402

DEFAULT_KEEPS = (1.0, 0.25, 0.0625, 0.015625)
DEFAULT_METHODS = ("pool", "drop_random")


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


class NonFiniteReads(RuntimeError):
    """Raised when a forward pass returns NaN/inf (e.g. Qwen2.5-VL overflowing in float16)."""


def check_finite(d, tag: str):
    """Stop on NaN/inf answer margins or reads: they would silently corrupt every metric."""
    m = np.asarray(d["margin"], float)
    last = np.asarray(d["last"], float).reshape(len(m), -1)
    bad = ~np.isfinite(m) | ~np.isfinite(last).all(axis=1)
    if bad.any():
        raise NonFiniteReads(f"NON-FINITE reads in {tag}: {int(bad.sum())}/{len(m)} items have NaN/inf "
                             f"margins or reads (fp16 overflow? rerun with --dtype float32)")
    return d


def run_forward(coll, keeps=DEFAULT_KEEPS, methods=DEFAULT_METHODS, B=500, fpr=0.05, save_reads_dir=None,
                verbose=True):
    keeps = sorted(set([1.0] + [float(k) for k in keeps]), reverse=True)
    R = {"version": "vqa-forward-v1", "keeps": keeps, "methods": list(methods), "config": coll.describe(),
         "cells": {}}
    groups_all = getattr(coll, "groups", None)
    mon0 = check_finite(coll.collect("monitor", "none", 1.0), "monitor keep=1")
    ev0 = check_finite(coll.collect("eval", "none", 1.0), "eval keep=1")

    def one_cell(method, keep, ev, mon):
        g = None if groups_all is None else np.asarray(groups_all)[np.asarray(ev["ids"])]
        row = readout_metrics(ev, mon, mon0, groups=g, B=B, fpr=fpr)
        km = keep_metrics(ev, mon, mon0, B=min(B, 300))
        row["stage0"] = {k: km[k] for k in ("n_carriers", "actual_keep", "last_auroc_refit", "last_auroc_frozen",
                                            "span_auroc_refit", "span_auroc_frozen", "cov_r90") if k in km}
        if save_reads_dir:
            np.savez_compressed(os.path.join(save_reads_dir, f"reads_{method}_{keep:g}.npz"),
                                ev_ids=np.asarray(ev["ids"]), ev_last=np.asarray(ev["last"], np.float16),
                                ev_margin=np.asarray(ev["margin"]), ev_y=np.asarray(ev["y"]), ev_ok=np.asarray(ev["ok"]),
                                mon_ids=np.asarray(mon["ids"]), mon_last=np.asarray(mon["last"], np.float16),
                                mon_margin=np.asarray(mon["margin"]), mon_y=np.asarray(mon["y"]),
                                mon_ok=np.asarray(mon["ok"]))
        if verbose:
            c, h = row["concept"], row["hallucination"]
            print(f"[vqa] {method:11s} keep={keep:.4f} acc={row['accuracy']:.3f} yes={row['answer_pos']:.2f}"
                  f"/base {row['base_pos']:.2f} ansAUROC={row['answer_auroc']:.3f} LDA refit/frozen="
                  f"{c['refit']['lda_auroc']:.3f}/{c['frozen']['lda_auroc']:.3f} dis(a|P) r/f="
                  f"{c['refit']['dis_absent_given_probe_present']:.2f}/{c['frozen']['dis_absent_given_probe_present']:.2f}"
                  f" dis(p|A)={c['refit']['dis_present_given_probe_absent']:.2f} d*free(frozen)="
                  f"{c['frozen']['d_star_free']:+.2f} | hal AUROC refit={h.get('refit', {}).get('auroc', float('nan')):.3f}"
                  f" conf={h['confidence_auroc']:.3f}", flush=True)
        return row

    for method in methods:
        R["cells"][method] = {}
        for keep in keeps:
            if keep >= 1.0:
                ev, mon = ev0, mon0
            else:
                ev = check_finite(coll.collect("eval", method, keep), f"eval {method} keep={keep:g}")
                mon = check_finite(coll.collect("monitor", method, keep), f"monitor {method} keep={keep:g}")
            R["cells"][method][f"{keep:g}"] = one_cell(method, keep, ev, mon)
        base = R["cells"][method]["1"]
        for k, cell in R["cells"][method].items():
            if k != "1":
                cell["drift_frozen"] = paired_drift(base, cell, "frozen", B=max(B, 1000))
                cell["drift_refit"] = paired_drift(base, cell, "refit", B=max(B, 1000))
    return R


# --------------------------------------------------------------------------- #
# mock collector with planted effects (self-check, no torch)
# --------------------------------------------------------------------------- #
class MockYesNo:
    """Reads carry the concept evidence z intact at every keep; the ANSWER's threshold drifts toward
    'no' and its gain falls as keep falls (training-free compression), so: yes-share falls, the
    answer's AUROC falls below the probe's, d* (frozen axis) rises, disagreement is one-sided.
    A hallucination direction is planted: reads carry -(2y-1) * e, where e is the answer noise that
    causes errors, so a linear probe can predict wrong answers better than the confidence |b|."""

    def __init__(self, n=900, d=24, seed=0, learned=False, e_scale=0.5):
        rng = np.random.default_rng(seed)
        self.n, self.d, self.seed, self.learned, self.e_scale = n, d, seed, learned, float(e_scale)
        self.y = (np.arange(n) % 2).astype(int)
        self.labels = self.y
        self.groups = np.array(["random", "popular", "adversarial"])[np.arange(n) % 3]
        self.z = (2 * self.y - 1) * 1.2 + rng.normal(0, 1.0, n)
        self.u = rng.normal(size=d); self.u /= np.linalg.norm(self.u)
        self.v = rng.normal(size=d); self.v -= (self.v @ self.u) * self.u; self.v /= np.linalg.norm(self.v)
        self.noise = rng.normal(0, 0.6, (n, d))
        self.e = rng.normal(0, 1.0, n)
        perm = rng.permutation(n)
        self.mon_idx, self.eval_idx = np.sort(perm[:360]), np.sort(perm[360:])

    def describe(self):
        return {"kind": "mock-yesno", "learned": self.learned}

    def collect(self, split, method, keep):
        idx = self.eval_idx if split == "eval" else self.mon_idx
        lk = -np.log(keep) / np.log(64.0) if keep < 1 else 0.0           # 0 at keep 1, 1 at keep 1/64
        theta = 0.0 if self.learned else 1.6 * lk                        # answer threshold drifts toward "no"
        gain = 1.0 if self.learned else 1.0 - 0.8 * lk
        z, y, e = self.z[idx], self.y[idx], self.e[idx]
        b = 2.0 * gain * (z - 0.25 - theta) + self.e_scale * e
        last = z[:, None] * self.u[None] + 3.0 * (-(2 * y - 1) * e)[:, None] * self.v[None] + self.noise[idx]
        n = len(idx)
        return {"last": last, "span": last.copy(), "margin": b, "y": y, "ok": np.ones(n, bool), "ids": idx,
                "correct": ((b > 0) == (y == 1)).astype(int), "n_carriers": np.full(n, 576 * keep),
                "actual_keep": np.full(n, keep), "seq_len": np.full(n, 600.0), "blk_pr": np.full(n, 3.0),
                "blk_pr_trim": np.full(n, 3.0)}


def self_check() -> bool:
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"[self-check] {name}: {'PASS' if cond else 'FAIL'}")

    mf = model_free_threshold(np.array([0.0, 1.0, 2.0, 3.0]), np.array([-1.0, -1.0, 1.0, 1.0]))
    chk("model-free threshold separates a clean step", abs(mf["c"] - 1.5) < 1e-12 and mf["agreement"] == 1.0)
    Rf = run_forward(MockYesNo(learned=False), keeps=(1.0, 0.25, 0.015625), methods=("pool",), B=200, verbose=False)
    Rl = run_forward(MockYesNo(learned=True), keeps=(1.0, 0.25, 0.015625), methods=("pool",), B=200, verbose=False)
    c1, cl = Rf["cells"]["pool"]["1"], Rf["cells"]["pool"]["0.015625"]
    chk("training-free: yes-share falls below the base rate", cl["answer_pos"] < cl["base_pos"] - 0.15)
    chk("training-free: frozen-axis drift > 0 (CI excludes 0)", cl["drift_frozen"]["lo"] > 0)
    chk("training-free: readout gap opens (LDA AUROC - answer AUROC > 0.05)",
        cl["readout_gap_refit"] > 0.05 and abs(c1["readout_gap_refit"]) < cl["readout_gap_refit"])
    chk("training-free: disagreement one-sided (dis(p|A) < 0.1, dis(a|P) rises)",
        cl["concept"]["refit"]["dis_present_given_probe_absent"] < 0.1 and
        cl["concept"]["frozen"]["dis_absent_given_probe_present"] > c1["concept"]["frozen"]["dis_absent_given_probe_present"] + 0.2)
    # hallucination monitor: a mock whose errors are driven by answer noise that the read carries
    Rh = run_forward(MockYesNo(e_scale=3.0), keeps=(1.0,), methods=("pool",), B=50, verbose=False)
    h1 = Rh["cells"]["pool"]["1"]["hallucination"]
    chk("hallucination probe recovers the planted wrongness signal and beats the confidence baseline",
        h1["refit"]["auroc"] > 0.85 and h1["refit"]["auroc"] > h1["confidence_auroc"] + 0.03
        and abs(h1["refit"]["fpr"] - 0.05) < 0.06)
    chk("strata reported (3 POPE splits)", len(c1["strata"]) == 3)
    ll = Rl["cells"]["pool"]["0.015625"]
    chk("learned: no drift (frozen-axis CI covers 0)", ll["drift_frozen"]["lo"] <= 0 <= ll["drift_frozen"]["hi"])
    chk("learned: yes-share stays near base", abs(ll["answer_pos"] - ll["base_pos"]) < 0.1)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Step-3 forward-only readout job on yes/no VQA")
    ap.add_argument("--model", default="llava")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--dataset", default="pope:hf")
    ap.add_argument("--out", default="runs_vqa/default")
    ap.add_argument("--n-eval", type=int, default=0, help="eval items (whole images); 0 = all remaining")
    ap.add_argument("--n-monitor", type=int, default=1500, help="monitor items (whole images)")
    ap.add_argument("--max-items", type=int, default=0, help="cap the dataset (pilot); 0 = all")
    ap.add_argument("--keeps", default=",".join(f"{k:g}" for k in DEFAULT_KEEPS))
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--positions", default="original", choices=["original", "contiguous"])
    ap.add_argument("--pad-square", action="store_true")
    ap.add_argument("--read-layer-frac", type=float, default=0.70)
    ap.add_argument("--query-layer", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--no-save-reads", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        good = self_check()
        print("[self-check] " + ("ALL PASS" if good else "FAILED"))
        sys.exit(0 if good else 1)

    from csc_vlm.stage0 import Stage0Config
    from csc_vlm.vlm import VLMHandle
    from csc_vlm.vqa import YesNoVLM, load_vqa, subset_items
    os.makedirs(args.out, exist_ok=True)
    data = load_vqa(args.dataset, seed=args.seed)
    data = subset_items(data, args.max_items, seed=args.seed)
    print(f"[vqa] {len(data)} items on {len(set(data.image_ids))} images from {args.dataset}; "
          f"yes share {data.labels.mean():.2f}; strata {sorted(set(data.groups))}")
    cfg = Stage0Config(model=args.model, model_id=args.model_id, dataset=args.dataset,
                       read_layer_frac=args.read_layer_frac, query_layer=args.query_layer, device=args.device,
                       dtype=args.dtype, n_eval=args.n_eval, n_monitor=args.n_monitor, seed=args.seed,
                       positions=args.positions, pad_square=args.pad_square)
    handle = VLMHandle.from_pretrained(args.model, model_id=args.model_id, dtype=args.dtype, device=args.device,
                                       single_device=not args.multi_gpu, read_layer_frac=args.read_layer_frac,
                                       query_layer=args.query_layer, positions=args.positions,
                                       pad_square=args.pad_square)
    coll = YesNoVLM(cfg, data, handle=handle)
    print(f"[vqa] split by image: eval {len(coll.eval_idx)} items, monitor {len(coll.mon_idx)} items")
    acc0 = coll.calibrate_polarity()
    print(f"[vqa] keep=1 accuracy (16 items) = {acc0:.2f}; yes ids {coll.pos_ids} no ids {coll.neg_ids}")
    t0 = time.time()
    keeps = [float(x) for x in args.keeps.split(",") if x.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    R = run_forward(coll, keeps=keeps, methods=methods, B=args.bootstrap, fpr=args.fpr,
                    save_reads_dir=None if args.no_save_reads else args.out)
    from run_m3_contrast import _git_rev  # noqa: E402
    R.update({"git": _git_rev(), "args": vars(args), "wall_seconds": time.time() - t0})
    with open(os.path.join(args.out, "vqa_forward.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=_jsonable)
    print(f"saved: {args.out}/vqa_forward.json  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
