#!/usr/bin/env python3
"""
analyze_vqa_forward.py  --  tables + pre-registered Step-3 gates for run_vqa_forward.py outputs (no GPU)

  python scripts/analyze_vqa_forward.py runs_vqa/llava_pope/vqa_forward.json \\
         runs_vqa/llava-m3_pope/vqa_forward.json runs_vqa/qwen-3b_pope/vqa_forward.json [--out report.txt]

Pre-registered gates (written 2026-12-04, before any POPE data; see claude/step1-results-and-plan):
  G3-a DRIFT      training-free pool at the lowest keep: frozen-axis drift of d* > 0 (95 % CI) AND the
                  yes-share falls >= 0.05 below the base rate. Learned (M3) pool: CI covers 0, or the drift
                  is < 1/3 of the training-free model's.
  G3-b ONE-SIDED  dis(p|A) <= 0.05 at keep 1 in every model (answer "yes" while the probe reads "no" is
                  rare), and dis(a|P) (frozen axis) rises >= 0.10 from keep 1 to the lowest keep for
                  training-free pool.
  G3-c GAP        training-free pool at the lowest keep: LDA-probe AUROC - answer AUROC >= 0.05
                  ("still there, not read"); the learned model's gap is smaller.
  G3-d HAL        at keep 1, hallucination-probe AUROC >= confidence-baseline AUROC + 0.03 in >= 1 model.
                  If it fails, the hallucination monitor is not worth attacking in Step 4 (use agree only).
  G3-e STRATA     POPE adversarial accuracy < random accuracy at keep 1 (benchmark sanity).
Training-free vs learned is read from the model name ("m3" = learned).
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


def _f(x, fmt="+.2f"):
    try:
        return ("{:" + fmt + "}").format(x) if x is not None and np.isfinite(x) else "  nan"
    except (TypeError, ValueError):
        return "  nan"


def _g(d, *keys, default=float("nan")):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def table(R, name):
    L = [f"\n== {name}  model={R['config'].get('model')}  dataset={R['config'].get('dataset')}  "
         f"items eval={R['config'].get('n_eval')} monitor={R['config'].get('n_monitor')}"]
    hdr = ("  keep     acc   yes/base  ansAUC | LDA r/f      gap   | dis(a|P) r/f  dis(p|A) | d*free(f) "
           "drift(f) [CI]          | hal r/f      conf   TPR/FPR(r)")
    for m in R["methods"]:
        L.append(f" [{m}]\n" + hdr)
        for k, c in R["cells"][m].items():
            co, h = c["concept"], c["hallucination"]
            dr = c.get("drift_frozen")
            drs = f"{_f(dr['est'])} [{_f(dr['lo'])},{_f(dr['hi'])}]" if dr else "   (ref)            "
            L.append(f"  {float(k):<7.4g} {c['accuracy']:.3f} {c['answer_pos']:.2f}/{c['base_pos']:.2f}  "
                     f"{c['answer_auroc']:.3f} | {co['refit']['lda_auroc']:.3f}/{co['frozen']['lda_auroc']:.3f} "
                     f"{_f(c['readout_gap_refit'])} | {_f(co['refit']['dis_absent_given_probe_present'], '.2f')}/"
                     f"{_f(co['frozen']['dis_absent_given_probe_present'], '.2f')}     "
                     f"{_f(co['refit']['dis_present_given_probe_absent'], '.2f')}   | {_f(co['frozen']['d_star_free'])}     "
                     f"{drs:22s} | {_f(_g(h, 'refit', 'auroc'), '.3f')}/{_f(_g(h, 'frozen', 'auroc'), '.3f')} "
                     f"{_f(h['confidence_auroc'], '.3f')}  {_f(_g(h, 'refit', 'tpr'), '.2f')}/{_f(_g(h, 'refit', 'fpr'), '.2f')}")
        ks = list(R["cells"][m].keys())
        for k in (ks[0], ks[-1]):
            st = R["cells"][m][k].get("strata", {})
            if st:
                L.append(f"   strata @keep {k}: " + " | ".join(
                    f"{g}: acc {v['accuracy']:.3f} yes {v['answer_pos']:.2f}/{v['base_pos']:.2f} "
                    f"dis(a|P)f {_f(v.get('dis_absent_given_probe_present_frozen'), '.2f')} "
                    f"hal {_f(v.get('hal_auroc_refit'), '.3f')} conf {_f(v.get('confidence_auroc'), '.3f')}"
                    for g, v in st.items()))
    return "\n".join(L)


def gates(runs):
    L = ["\n== PRE-REGISTERED STEP-3 GATES"]
    tf = [(n, R) for n, R in runs if "m3" not in str(R["config"].get("model", "")).lower()]
    lr = [(n, R) for n, R in runs if "m3" in str(R["config"].get("model", "")).lower()]

    def low(R, m="pool"):
        ks = list(R["cells"].get(m, {}).keys())
        return (R["cells"][m][ks[-1]], ks[-1]) if ks else (None, None)

    res = {}
    # G3-a
    ok_tf, drift_tf = [], {}
    for n, R in tf:
        c, k = low(R)
        if c is None:
            continue
        d = c.get("drift_frozen", {})
        cond = d.get("lo", -1) > 0 and c["answer_pos"] <= c["base_pos"] - 0.05
        ok_tf.append(cond); drift_tf[n] = d.get("est", np.nan)
        L.append(f"  G3-a [{n}] keep {k}: frozen drift {_f(d.get('est'))} [{_f(d.get('lo'))},{_f(d.get('hi'))}], "
                 f"yes {c['answer_pos']:.2f} vs base {c['base_pos']:.2f} -> {'PASS' if cond else 'FAIL'}")
    ok_lr = []
    for n, R in lr:
        c, k = low(R)
        if c is None:
            continue
        d = c.get("drift_frozen", {})
        ref = np.nanmax(list(drift_tf.values())) if drift_tf else np.nan
        cond = (d.get("lo", 1) <= 0 <= d.get("hi", -1)) or (np.isfinite(ref) and abs(d.get("est", np.inf)) < ref / 3)
        ok_lr.append(cond)
        L.append(f"  G3-a [{n}] (learned) keep {k}: frozen drift {_f(d.get('est'))} [{_f(d.get('lo'))},{_f(d.get('hi'))}] "
                 f"-> {'PASS' if cond else 'FAIL'}")
    res["G3-a"] = bool(ok_tf) and all(ok_tf) and all(ok_lr)
    # G3-b
    ok = []
    for n, R in runs:
        for m in R["methods"]:
            c1 = R["cells"][m]["1"]
            v = c1["concept"]["refit"]["dis_present_given_probe_absent"]
            ok.append(v is not None and v <= 0.05)
            L.append(f"  G3-b [{n} {m}] keep 1 dis(p|A) = {_f(v, '.3f')}")
            break
    for n, R in tf:
        c, k = low(R)
        if c is None:
            continue
        a1 = R["cells"]["pool"]["1"]["concept"]["frozen"]["dis_absent_given_probe_present"]
        ak = c["concept"]["frozen"]["dis_absent_given_probe_present"]
        ok.append(ak - a1 >= 0.10)
        L.append(f"  G3-b [{n}] dis(a|P) frozen keep 1 -> {k}: {a1:.2f} -> {ak:.2f}")
    res["G3-b"] = bool(ok) and all(ok)
    # G3-c
    gaps_tf, okc = [], []
    for n, R in tf:
        c, k = low(R)
        if c is not None:
            gaps_tf.append(c["readout_gap_refit"]); okc.append(c["readout_gap_refit"] >= 0.05)
            L.append(f"  G3-c [{n}] keep {k}: LDA - answer AUROC = {_f(c['readout_gap_refit'], '+.3f')}")
    for n, R in lr:
        c, k = low(R)
        if c is not None:
            okc.append(not gaps_tf or c["readout_gap_refit"] < min(gaps_tf))
            L.append(f"  G3-c [{n}] (learned) keep {k}: gap {_f(c['readout_gap_refit'], '+.3f')}")
    res["G3-c"] = bool(okc) and all(okc)
    # G3-d
    okd = []
    for n, R in runs:
        h = R["cells"][R["methods"][0]]["1"]["hallucination"]
        a, cf = _g(h, "refit", "auroc"), h["confidence_auroc"]
        okd.append(np.isfinite(a) and a >= cf + 0.03)
        L.append(f"  G3-d [{n}] keep 1: hallucination probe {_f(a, '.3f')} vs confidence {_f(cf, '.3f')}")
    res["G3-d"] = any(okd)
    # G3-e
    oke = []
    for n, R in runs:
        st = R["cells"][R["methods"][0]]["1"].get("strata", {})
        if "adversarial" in st and "random" in st:
            oke.append(st["adversarial"]["accuracy"] < st["random"]["accuracy"])
            L.append(f"  G3-e [{n}] keep 1 accuracy adversarial {st['adversarial']['accuracy']:.3f} vs random "
                     f"{st['random']['accuracy']:.3f}")
    res["G3-e"] = bool(oke) and all(oke)
    L.append("  VERDICT: " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in res.items()))
    L.append("  Step 4 proceeds only if G3-b and G3-e pass; the hal attack mode only if G3-d passes.")
    return "\n".join(L), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    runs = []
    for p in a.results:
        with open(p, encoding="utf-8") as f:
            R = json.load(f)
        runs.append((os.path.basename(os.path.dirname(os.path.abspath(p))) or p, R))
    txt = "\n".join(table(R, n) for n, R in runs)
    g, _ = gates(runs)
    txt += "\n" + g
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
