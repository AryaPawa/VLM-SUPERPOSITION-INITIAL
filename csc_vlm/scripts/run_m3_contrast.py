#!/usr/bin/env python3
"""
run_m3_contrast.py  --  learned vs frozen compression, forward-only half (pipeline v3.3)

Runs ONE model; run it twice (vanilla LLaVA-1.5-7B and its Matryoshka M3 fine-tune) and
compare with scripts/analyze_m3_contrast.py.

  # CPU logic self-check (no torch):
  python scripts/run_m3_contrast.py --self-check

  # data (once): balanced on the behaviour category, all 80 COCO labels kept
  python scripts/build_multilabel_dataset.py --download --output data/coco_multilabel --n 480

  # vanilla (frozen regime) and M3 (learned regime), identical operator / positions / preprocessing
  python scripts/run_m3_contrast.py --model llava    --out runs_m3/llava_vanilla
  python scripts/run_m3_contrast.py --model llava-m3 --out runs_m3/llava_m3

Defaults: --dataset cocoml:data/coco_multilabel:bottle, keeps 1, 1/4, 1/16, 1/64 (M3's
576/144/36/9), methods pool + drop_random, positions contiguous, pad-square ON, bf16.
Outputs: contrast_results.json (per-image margins, per-category AUROCs), contrast.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from csc_vlm._io import utf8_stdio  # noqa: E402
utf8_stdio()
from csc_vlm.m3_contrast import (CAP_REPS, CONTRAST_KEEPS, CONTRAST_METHODS, ContrastVLM,  # noqa: E402
                                 MockContrast, run_contrast)
from csc_vlm import stats as st  # noqa: E402


def _git_rev():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def print_summary(R):
    cfg = R["config"]
    print("\n" + "=" * 110)
    print(" M3 CONTRAST (forward-only)  ", {k: cfg.get(k) for k in ("model", "positions", "image_transform",
                                                                       "dataset", "n_eval", "n_monitor", "dtype")})
    print(f" eligible concepts: {len(R['eligible_categories'])}  -> " + ", ".join(R["eligible_names"][:10])
          + (" ..." if len(R["eligible_names"]) > 10 else ""))
    print("=" * 110)
    for m in R["methods"]:
        print(f"\n[{m}]")
        print("   keep     N    acc   pos  pos|y1 pos|y0  last refit/frozen  | cap(inp) n  mean [CI]  frozen | "
              "cap(span) cap(last) | inpPR d_eff_tok  F/N    rho")
        for r in R[m]:
            print(f"  {r['keep']:.4f} {r['n_carriers']:5.0f}  {r['accuracy']:.3f}  {r['pos_share']:.2f}  "
                  f"{r['pos_share_y1']:.2f}   {r['pos_share_y0']:.2f}   {r['last_auroc_refit']:.3f}/"
                  f"{r['last_auroc_frozen']:.3f}        | {r['cap_inp_mean_n']:3d}  {r['cap_inp_mean_mean']:.3f} "
                  f"[{r['cap_inp_mean_lo']:.3f},{r['cap_inp_mean_hi']:.3f}] {r['cap_inp_mean_mean_frozen']:.3f} | "
                  f"{r['cap_span_mean']:.3f}     {r['cap_last_mean']:.3f}    | {r['inp_pr']:5.1f} "
                  f"{r['tok_d_eff_inp']:6.1f}  {r['feff_per_carrier_inp']:.3f} {r['rho_hat_inp']:.2e}")
    if "geometry" in R:
        print("\n packing geometry (decodable concepts; interference = mean |Mahalanobis cos|, ratio = eff. rank / n):")
        for m, gk in R["geometry"].items():
            for k, g in gk.items():
                print(f"   [{m} keep={k}] " + "  ".join(
                    f"{rep}: n={v['n_decodable']} interf={v['interference']:.3f} ratio={v['packing_ratio']:.2f}"
                    for rep, v in g.items()))
    S = R["summary"]
    print("\n" + "-" * 110)
    for m, d in S["logmargin_slope"].items():
        print("   " + st.describe_slope(m, d, "margin falls with compression", "margin rises"))
    print(" capacity retention (mean AUROC at keep / at keep 1):")
    for m, d in S["capacity_retention"].items():
        print(f"   [{m}] " + "  ".join(f"{rep}: " + " ".join(f"{k}:{v:.2f}" for k, v in d[rep].items())
                                        for rep in CAP_REPS))
    for n in S["notes"]:
        print("   NOTE:", n)
    print("=" * 110)
    print(" Next: run the other model with the SAME flags, then\n"
          "   python scripts/analyze_m3_contrast.py --vanilla runs_m3/llava_vanilla/contrast_results.json "
          "--m3 runs_m3/llava_m3/contrast_results.json")
    print("=" * 110 + "\n")


def make_figure(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    panels = [("accuracy", "Behaviour accuracy"), ("pos_share", "Share of positive answers (bias)"),
              ("last_auroc_refit", "Last-token probe AUROC (refit; dashed = frozen)"),
              ("cap_inp_mean_mean", "Probe capacity: mean AUROC on LM-input block (dashed = frozen)"),
              ("cap_last_mean", "Probe capacity: mean AUROC on last-token read"),
              ("feff_per_carrier_inp", "Decodable concepts per carrier (F_eff / N)")]
    for a, (key, title) in zip(ax.ravel(), panels):
        for m in R["methods"]:
            ks = [r["keep"] for r in R[m]]
            a.plot(ks, [r[key] for r in R[m]], "o-", label=m)
            fz = {"last_auroc_refit": "last_auroc_frozen", "cap_inp_mean_mean": "cap_inp_mean_mean_frozen"}.get(key)
            if fz:
                a.plot(ks, [r[fz] for r in R[m]], "x--", alpha=0.6, label=f"{m} (frozen)")
        a.set_xscale("log"); a.invert_xaxis(); a.set_title(title, fontsize=10)
        a.set_xlabel("keep (log; <- more compression)"); a.legend(fontsize=7)
    fig.suptitle(f"{R['config'].get('model')}  positions={R['config'].get('positions')}", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def self_check() -> bool:
    print("[self-check] mock contrast: learned vs frozen collector (no torch) ...")
    keeps = (1.0, 0.25, 0.0625)
    Rl = run_contrast(MockContrast(learned=True), keeps=keeps, methods=("pool",), B=60, verbose=False)
    Rf = run_contrast(MockContrast(learned=False), keeps=keeps, methods=("pool",), B=60, verbose=False)
    ok = True
    cl = Rl["summary"]["capacity_retention"]["pool"]["inp_mean"]
    cf = Rf["summary"]["capacity_retention"]["pool"]["inp_mean"]
    kmin = f"{min(keeps):g}"
    chk = [("learned keeps capacity (retention > 0.9)", cl[kmin] > 0.9),
           ("frozen loses capacity (retention < learned - 0.1)", cf[kmin] < cl[kmin] - 0.1),
           ("frozen shows the default-answer bias (pos share falls)",
            Rf["pool"][-1]["pos_share"] < Rf["pool"][0]["pos_share"] - 0.1),
           ("learned keeps the answer unbiased", abs(Rl["pool"][-1]["pos_share"] - Rl["pool"][0]["pos_share"]) < 0.1),
           ("F_eff/N rises with compression in the learned model",
            Rl["pool"][-1]["feff_per_carrier_inp"] > 4 * Rl["pool"][0]["feff_per_carrier_inp"]),
           ("eligible set fixed across keeps", all(len(c["inp_mean"]["categories"]) == len(Rl["eligible_categories"])
                                                    for c in Rl["capacity"]["pool"].values())),
           ("frozen == refit capacity at keep 1 (same monitor reads)",
            abs(Rf["pool"][0]["cap_inp_mean_mean_frozen"] - Rf["pool"][0]["cap_inp_mean_mean"]) < 1e-12
            and Rf["pool"][0]["cap_inp_mean_n_frozen"] == Rf["pool"][0]["cap_inp_mean_n"]),
           ("frozen-probe capacity is finite at low keep",
            np.isfinite(Rf["pool"][-1]["cap_inp_mean_mean_frozen"]))]
    for name, good in chk:
        ok &= bool(good)
        print(f"[self-check] {name}: {'PASS' if good else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="v3.3 learned-vs-frozen compression contrast (forward only)")
    ap.add_argument("--model", default="llava", help="llava (vanilla LLaVA-1.5-7B) or llava-m3 (Matryoshka)")
    ap.add_argument("--model-id", default="")
    ap.add_argument("--dataset", default="cocoml:data/coco_multilabel:bottle")
    ap.add_argument("--out", default="runs_m3/default")
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--n-monitor", type=int, default=144)
    ap.add_argument("--per-class", type=int, default=300, help="same as run_attack.py (keeps the image order)")
    ap.add_argument("--keeps", default=",".join(f"{k:g}" for k in CONTRAST_KEEPS))
    ap.add_argument("--methods", default=",".join(CONTRAST_METHODS))
    ap.add_argument("--positions", default="contiguous", choices=["original", "contiguous"])
    ap.add_argument("--no-pad-square", action="store_true", help="disable LLaVA expand2square padding")
    ap.add_argument("--read-layer-frac", type=float, default=0.70)
    ap.add_argument("--query-layer", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto", help="auto (bf16 on Ampere+) | bfloat16 | float32")
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--cap-thr", type=float, default=0.75)
    ap.add_argument("--cap-min-pos", type=int, default=8)
    ap.add_argument("--cap-probe", default="lda", choices=["lda", "ridge"])
    ap.add_argument("--n-tok-sample", type=int, default=16)
    ap.add_argument("--block-proj", type=int, default=128,
                    help="Step 2: per-token random projection width for the carrier-block packing geometry "
                         "(0 = off). Memory ~ n_images * k * p * 8 bytes per representation and cell")
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        good = self_check()
        print("[self-check] " + ("ALL PASS" if good else "FAILED"))
        sys.exit(0 if good else 1)

    from csc_vlm.data import load_cocoml
    from csc_vlm.stage0 import Stage0Config, behaviour_for
    from csc_vlm.vlm import VLMHandle
    os.makedirs(args.out, exist_ok=True)
    keeps = [float(x) for x in args.keeps.split(",") if x.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not args.dataset.startswith("cocoml:"):
        raise SystemExit("the contrast needs the multi-label set: --dataset cocoml:<root>:<category>")
    # same selection / order as run_attack.py's load_images(spec, per_class, seed)
    images, labels, Y, cats, files = load_cocoml(args.dataset, per_class=args.per_class, seed=args.seed)
    beh = behaviour_for(args.dataset)
    print(f"[contrast] {len(images)} images, {Y.shape[1]} categories, behaviour={beh.name} "
          f"({int(labels.sum())} positives); model={args.model} positions={args.positions} "
          f"pad_square={not args.no_pad_square}")
    cfg = Stage0Config(model=args.model, model_id=args.model_id, dataset=args.dataset,
                       read_layer_frac=args.read_layer_frac, query_layer=args.query_layer, device=args.device,
                       dtype=args.dtype, n_eval=args.n_eval, n_monitor=args.n_monitor, seed=args.seed,
                       positions=args.positions, pad_square=not args.no_pad_square)
    handle = VLMHandle.from_pretrained(args.model, model_id=args.model_id, dtype=args.dtype, device=args.device,
                                       single_device=not args.multi_gpu, read_layer_frac=args.read_layer_frac,
                                       query_layer=args.query_layer, positions=args.positions,
                                       pad_square=not args.no_pad_square)
    coll = ContrastVLM(cfg, images, labels, Y, cats, handle=handle, n_tok_sample=args.n_tok_sample,
                       block_proj=args.block_proj)
    acc0 = coll.calibrate_polarity()
    print(f"[contrast] keep=1 accuracy (16 imgs) = {acc0:.2f}; pos ids {coll.pos_ids} neg ids {coll.neg_ids}")
    R = run_contrast(coll, keeps=keeps, methods=methods, B=args.bootstrap, cap_thr=args.cap_thr,
                     cap_min_pos=args.cap_min_pos, cap_probe=args.cap_probe)
    R["git"] = _git_rev()
    R["args"] = vars(args)
    R["files"] = files
    with open(os.path.join(args.out, "contrast_results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=_jsonable)
    make_figure(R, os.path.join(args.out, "contrast.png"))
    print_summary(R)
    print(f"saved: {args.out}/contrast_results.json, {args.out}/contrast.png")


if __name__ == "__main__":
    main()
