#!/usr/bin/env python3
"""
analyze_m3_contrast.py  --  pair the vanilla and M3 runs (no GPU; pipeline v3.3)

  python scripts/analyze_m3_contrast.py --vanilla runs_m3/llava_vanilla/contrast_results.json \
                                        --m3      runs_m3/llava_m3/contrast_results.json \
                                       [--attack-vanilla runs_attack/llava_vanilla_patch/attack_results.json \
                                        --attack-m3      runs_attack/llava_m3_patch/attack_results.json]

Pre-registered reading (claude/m3-contrast-plan-2026-11-14.md):

  G-PACK (learned packing). Per eligible concept c and keep k, the retention
      d_c(k) = [AUROC_M3(c,k) - AUROC_M3(c,1)] - [AUROC_van(c,k) - AUROC_van(c,1)]
      on the LM-INPUT block (mean carrier). PASS iff the bootstrap CI (over concepts) of
      mean_c d_c(k) lies above 0 at keeps 1/16 AND 1/64 for ``pool``.
      Supporting: F_eff / N and rho_hat rise more for M3; M3 pool >> M3 drop_random
      (the model learned POOLED inputs, not dropped ones).
  G-SIGN (sign-corrected mechanism, attack half, patch leaf, pool). In the LEARNED model:
      slope(log OC_free) > 0 (plain attacks get cheaper: interference, Stevinson)  AND
      slope(log T_true)  < 0 (hidden attacks get relatively dearer: coupling).
      Difference of slopes (M3 - vanilla) from per-image paired differences, same images.
  Everything is two-sided; CIs are cluster bootstraps (images for slopes, concepts for
  capacity).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from csc_vlm._io import utf8_stdio  # noqa: E402
utf8_stdio()
from csc_vlm import stats as st  # noqa: E402
from csc_vlm.attack_analysis import rows_of  # noqa: E402
from csc_vlm.attack_diagnostics import free_star  # noqa: E402
from csc_vlm.m3_contrast import CAP_REPS, GEOM_REPS  # noqa: E402
from csc_vlm.packing import geometry_contrast  # noqa: E402


def _row(R, m, keep):
    for r in R.get(m, []):
        if abs(r["keep"] - keep) < 1e-9:
            return r
    return None


def _fm(d):
    return f"{d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] (n={d['n']})"


def _fs(d):
    if d is None or not np.isfinite(d.get("slope", np.nan)):
        return "   n/a"
    star = "*" if (np.isfinite(d["lo"]) and (d["lo"] > 0 or d["hi"] < 0)) else " "
    return f"{d['slope']:+.3f}{star}[{d['lo']:+.3f},{d['hi']:+.3f}]"


# --------------------------------------------------------------------------- #
# forward half
# --------------------------------------------------------------------------- #
def capacity_contrast(Rv, Rm, method, rep, B=2000, seed=0):
    """Per-concept retention differences (M3 - vanilla) at each keep, CI over concepts."""
    cv, cm = Rv["capacity"].get(method, {}), Rm["capacity"].get(method, {})
    keys = [k for k in cv if k in cm]
    if not keys:
        return {}
    k1 = next((k for k in keys if abs(float(k) - 1.0) < 1e-9), None)
    if k1 is None:
        return {}
    av1, am1 = cv[k1][rep]["auroc"], cm[k1][rep]["auroc"]
    cats = [c for c in av1 if c in am1]
    out = {}
    rng = np.random.default_rng(seed)
    for k in keys:
        if k == k1:
            continue
        avk, amk = cv[k][rep]["auroc"], cm[k][rep]["auroc"]
        d = np.array([(amk[c] - am1[c]) - (avk[c] - av1[c]) for c in cats if c in avk and c in amk])
        if len(d) == 0:
            continue
        bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
        out[k] = {"mean": float(d.mean()), "lo": float(np.quantile(bs, 0.025)),
                  "hi": float(np.quantile(bs, 0.975)), "n": int(len(d)),
                  "ret_m3": float(np.mean([amk[c] - am1[c] for c in cats if c in amk])),
                  "ret_van": float(np.mean([avk[c] - av1[c] for c in cats if c in avk]))}
    return out


def invariant_reps(R, method, tol=1e-9):
    """Representations whose per-concept AUROCs are identical at every keep for this method. For ``pool``
    with equal kernel=stride groups the mean of the pooled carriers equals the mean of all carriers, so
    ``inp_mean`` is the same vector at every keep: any statistic on it is 0 by construction (Step-1 finding)."""
    cap = R["capacity"].get(method, {})
    out = []
    for rep in CAP_REPS:
        vals = [cap[k][rep]["auroc"] for k in cap if rep in cap[k]]
        if len(vals) >= 2 and all(set(v) == set(vals[0]) and all(abs(v[c] - vals[0][c]) <= tol for c in v)
                                  for v in vals[1:]):
            out.append(rep)
    return out


def forward_report(Rv, Rm):
    L = ["=" * 112, " LEARNED (M3) vs FROZEN (vanilla LLaVA-1.5-7B) -- forward-only contrast",
         f"   vanilla: {Rv['config'].get('model')}  positions={Rv['config'].get('positions')}  "
         f"pad={Rv['config'].get('image_transform')}  n_eval={Rv['config'].get('n_eval')}",
         f"   m3:      {Rm['config'].get('model')}  positions={Rm['config'].get('positions')}  "
         f"pad={Rm['config'].get('image_transform')}  n_eval={Rm['config'].get('n_eval')}", "=" * 112]
    same_imgs = Rv.get("files") == Rm.get("files")
    L.append(f"   same image set: {same_imgs}   eligible concepts: vanilla {len(Rv['eligible_categories'])}, "
             f"m3 {len(Rm['eligible_categories'])}")
    if Rv["config"].get("positions") != Rm["config"].get("positions") or \
            Rv["config"].get("image_transform") != Rm["config"].get("image_transform"):
        L.append("   WARNING: positions / preprocessing differ between the runs; the contrast is confounded")
    methods = [m for m in Rv["methods"] if m in Rm["methods"]]
    for m in methods:
        L.append(f"\n[{m}]  (van = vanilla, m3 = Matryoshka; cap = mean probe AUROC over eligible concepts)")
        L.append("   keep     N   acc van/m3    pos van/m3    last refit van/m3  frozen van/m3  | cap(inp) van/m3 "
                 " frozen van/m3 | cap(last) van/m3 | F/N van/m3     inpPR van/m3")
        for rv in Rv[m]:
            rm = _row(Rm, m, rv["keep"])
            if rm is None:
                continue
            L.append(f"  {rv['keep']:.4f} {rv['n_carriers']:4.0f}  {rv['accuracy']:.3f}/{rm['accuracy']:.3f}   "
                     f"{rv['pos_share']:.2f}/{rm['pos_share']:.2f}     {rv['last_auroc_refit']:.3f}/{rm['last_auroc_refit']:.3f}"
                     f"       {rv['last_auroc_frozen']:.3f}/{rm['last_auroc_frozen']:.3f}   | "
                     f"{rv['cap_inp_mean_mean']:.3f}/{rm['cap_inp_mean_mean']:.3f}   "
                     f"{rv['cap_inp_mean_mean_frozen']:.3f}/{rm['cap_inp_mean_mean_frozen']:.3f} | "
                     f"{rv['cap_last_mean']:.3f}/{rm['cap_last_mean']:.3f}  | "
                     f"{rv['feff_per_carrier_inp']:.3f}/{rm['feff_per_carrier_inp']:.3f}   "
                     f"{rv['inp_pr']:5.1f}/{rm['inp_pr']:5.1f}")
        degen = sorted(set(invariant_reps(Rv, m)) | set(invariant_reps(Rm, m)))
        if degen:
            L.append(f"   DEGENERATE for {m}: {', '.join(degen)} identical at every keep (operator-invariant); "
                     "excluded from G-PACK, and F/N, rho_hat built on them are arithmetic")
        for rep in CAP_REPS:
            if rep in degen:
                continue
            cc = capacity_contrast(Rv, Rm, m, rep)
            if cc:
                L.append(f"   G-PACK on {rep:8s}: retention(M3) - retention(van), CI over concepts:  " +
                         "  ".join(f"k={k}: {v['mean']:+.3f}[{v['lo']:+.3f},{v['hi']:+.3f}] "
                                   f"(m3 {v['ret_m3']:+.3f} vs van {v['ret_van']:+.3f})" for k, v in cc.items()))
    if "pool" in methods and "inp_mean" in (set(invariant_reps(Rv, "pool")) | set(invariant_reps(Rm, "pool"))):
        L.append("\n G-PACK (pre-registered: pool, LM-input mean carrier): INVALID -- the statistic is identically 0 "
                 "by construction (pooling preserves the global mean). Not a FAIL. Use the read-layer rows above and "
                 "the block-level carrier test (Step 2).")
    elif "pool" in methods:
        cc = capacity_contrast(Rv, Rm, "pool", "inp_mean")
        small = [k for k in cc if float(k) <= 0.0625 + 1e-9]
        if small:
            passed = all(cc[k]["lo"] > 0 for k in small)
            L.append(f"\n G-PACK (pool, LM-input block, keeps {', '.join(small)}): "
                     f"{'PASS -- M3 retains more decodable concepts than vanilla under the same operator' if passed else 'FAIL / not shown -- no learned-packing advantage detected'}")
        if "drop_random" in methods:
            k_min = min(r["keep"] for r in Rm["pool"])
            rp, rd = _row(Rm, "pool", k_min), _row(Rm, "drop_random", k_min)
            if rp and rd:
                L.append(f" M3 internal control at keep={k_min:g}: pool cap(inp) {rp['cap_inp_mean_mean']:.3f} vs "
                         f"drop_random {rd['cap_inp_mean_mean']:.3f}; acc {rp['accuracy']:.3f} vs {rd['accuracy']:.3f} "
                         f"(M3 learned POOLED inputs; a gap here says the advantage is the learned operator, not the budget)")
    L.extend(geometry_report(Rv, Rm))
    L.append("\n R1 / bias (paired log|margin| slopes; beta>0 = margin falls):")
    for m in methods:
        L.append("   van " + st.describe_slope(m, Rv["summary"]["logmargin_slope"][m], "margin falls", "margin rises"))
        L.append("   m3  " + st.describe_slope(m, Rm["summary"]["logmargin_slope"][m], "margin falls", "margin rises"))
    return "\n".join(L)


def geometry_report(Rv, Rm):
    """Step-2 packing geometry. G-PACK v2 (pre-registered 2026-12-04, replaces the invalid inp_mean test):
    on the LM-input carrier BLOCK under pool, the M3 - vanilla change of concept interference
    [iota(k) - iota(1)] has a bootstrap CI (over concepts) above 0 at keeps 1/16 AND 1/64."""
    L = []
    gv, gm = Rv.get("geometry"), Rm.get("geometry")
    if not gv or not gm:
        return ["\n packing geometry: not in these runs (run_m3_contrast.py --block-proj > 0, Step-2 code)"]
    L.append("\n PACKING GEOMETRY (Step 2): interference = mean |Mahalanobis cos| among decodable concepts; "
             "ratio = effective rank / n_decodable (1 = orthogonal)")
    verdict = {}
    for m in [x for x in gv if x in gm]:
        ks = [k for k in gv[m] if k in gm[m]]
        for rep in GEOM_REPS:
            if rep not in gv[m][ks[0]] or rep not in gm[m][ks[0]]:
                continue
            line = []
            for k in ks:
                a, b = gv[m][k][rep], gm[m][k][rep]
                line.append(f"k={k}: van n={a['n_decodable']} i={a['interference']:.3f} r={a['packing_ratio']:.2f} | "
                            f"m3 n={b['n_decodable']} i={b['interference']:.3f} r={b['packing_ratio']:.2f}")
            L.append(f"   [{m} {rep:8s}] " + "  ||  ".join(line))
            k1 = next((k for k in ks if abs(float(k) - 1) < 1e-9), None)
            for k in ks:
                if k == k1 or k1 is None:
                    continue
                gc = geometry_contrast(gv[m][k1][rep], gv[m][k][rep], gm[m][k1][rep], gm[m][k][rep])
                L.append(f"      M3 - vanilla interference change @k={k}: {gc['est']:+.3f} [{gc['lo']:+.3f},{gc['hi']:+.3f}] "
                         f"(m3 {gc.get('m3_change', float('nan')):+.3f} vs van {gc.get('van_change', float('nan')):+.3f}; "
                         f"{gc['n_concepts']} concepts)")
                if m == "pool" and rep == "inp_blk" and float(k) <= 0.0625 + 1e-9:
                    verdict[k] = np.isfinite(gc["lo"]) and gc["lo"] > 0
    if verdict:
        ok = all(verdict.values())
        L.append(f"\n G-PACK v2 (pool, LM-input carrier block, keeps {', '.join(verdict)}): "
                 + ("PASS -- learned compression packs concepts into shared directions beyond the frozen model"
                    if ok else "FAIL / not shown -- no learned-packing signature in the carrier block"))
    return L


# --------------------------------------------------------------------------- #
# attack half
# --------------------------------------------------------------------------- #
def _cost_table(rows, method, sel="frozen", y=None, R=None):
    """(image, keep) -> {mode: (ak, cost)} for ok rows with positive cost (incl. the keep-1 baseline).
    With ``R`` (the attack_results dict) the free cost is replaced by OC_free* = min over every verified
    flip of the record (free, hidden modes, eq, PGD), so T* = OC_hidden / OC_free* >= 1 (Step-1 fix)."""
    d = {}
    for r in rows:
        if not ((r["method"] == method and r["sel"] == sel) or (r["method"] == "none" and r["keep"] >= 1.0)):
            continue
        if y is not None and r["y"] != y:
            continue
        if r["status"] == "ok" and r["cost"] is not None and r["cost"] > 0:
            d.setdefault((r["image"], r["keep"]), {})[r["mode"]] = (r["ak"], r["cost"])
    if R is not None:
        fstar = {}
        for rec in R["records"]:
            if "modes" not in rec:
                continue
            if not ((rec["method"] == method and rec.get("selection", "frozen") == sel) or rec["method"] == "none"):
                continue
            if y is not None and int(rec["y"]) != y:
                continue
            f = free_star(rec)
            if f["cost"] is not None and f["cost"] > 0:
                fstar[(int(rec["image"]), float(rec["keep"]))] = (float(rec["actual_keep"]), f["cost"])
        for key, v in fstar.items():
            d.setdefault(key, {})["free"] = v
    return d


def _slopes(tab, hm="thr"):
    xs, lf, lt, g = [], [], [], []
    for (img, k), modes in tab.items():
        if "free" in modes and hm in modes:
            ak, cf = modes["free"]; _, ct = modes[hm]
            xs.append(math.log(ak)); lf.append(math.log(cf)); lt.append(math.log(ct)); g.append(img)
    if len(set(g)) < 3:
        return None
    xs, lf, lt, g = map(np.asarray, (xs, lf, lt, g))
    return {"log_free": st.paired_slope(xs, lf, g), "log_T": st.paired_slope(xs, lt - lf, g),
            "log_thr": st.paired_slope(xs, lt, g), "n_images": int(len(set(g)))}


def _slope_diff(tv, tm, hm="thr"):
    xs, df, dT, g = [], [], [], []
    for key, mv in tv.items():
        mm = tm.get(key)
        if mm is None or not ({"free", hm} <= set(mv) and {"free", hm} <= set(mm)):
            continue
        ak = mv["free"][0]
        f_v, f_m = math.log(mv["free"][1]), math.log(mm["free"][1])
        t_v, t_m = math.log(mv[hm][1]) - f_v, math.log(mm[hm][1]) - f_m
        xs.append(math.log(ak)); df.append(f_m - f_v); dT.append(t_m - t_v); g.append(key[0])
    if len(set(g)) < 3:
        return None
    xs, df, dT, g = map(np.asarray, (xs, df, dT, g))
    return {"d_log_free": st.paired_slope(xs, df, g), "d_log_T": st.paired_slope(xs, dT, g),
            "n_images": int(len(set(g)))}


def attack_report(Av, Am, hm="thr"):
    rv, rm = rows_of(Av), rows_of(Am)
    methods = [m for m in Av["methods"] if m in Am["methods"]]
    L = ["\n" + "=" * 112, f" ATTACK HALF (patch leaf, frozen selection, hidden mode = {hm}): "
         "beta = d log X / d log keep; beta > 0 => X FALLS under compression", "=" * 112,
         f"   same images: {Av.get('images') == Am.get('images')}   vanilla leaf={Av['leaf']}  m3 leaf={Am['leaf']}"]
    L.append("   costs use OC_free* (min over every verified flip), so T* >= 1; rows by direction follow "
             "(y=1: toward 'absent', y=0: toward 'present')")
    for m in methods:
        tv, tm = _cost_table(rv, m, R=Av), _cost_table(rm, m, R=Am)
        sv, sm, sd = _slopes(tv, hm), _slopes(tm, hm), _slope_diff(tv, tm, hm)
        L.append(f"\n[{m}]")
        for yy in (0, 1):
            tvy, tmy = _cost_table(rv, m, y=yy, R=Av), _cost_table(rm, m, y=yy, R=Am)
            for name, s_ in (("vanilla", _slopes(tvy, hm)), ("m3     ", _slopes(tmy, hm))):
                if s_:
                    L.append(f"   y={yy} {name}: log OC_free* {_fs(s_['log_free'])}  log T* {_fs(s_['log_T'])}  "
                             f"(images {s_['n_images']})")
        for name, s in (("vanilla", sv), ("m3     ", sm)):
            if s:
                L.append(f"   {name}: log OC_free {_fs(s['log_free'])}  log T_true {_fs(s['log_T'])}  "
                         f"log OC_{hm} {_fs(s['log_thr'])}  (images {s['n_images']})")
            else:
                L.append(f"   {name}: too few paired successes")
        if sd:
            L.append(f"   M3 - vanilla (per-image differences): d log OC_free {_fs(sd['d_log_free'])}  "
                     f"d log T_true {_fs(sd['d_log_T'])}  (images {sd['n_images']})")
        if m == "pool" and sm:
            free_ok = sm["log_free"]["lo"] > 0
            T_ok = sm["log_T"]["hi"] < 0
            L.append(f"   G-SIGN (learned model, pool): plain attacks cheaper (beta_free > 0): "
                     f"{'YES' if free_ok else 'no'};  monitor leverage rises (beta_T < 0): {'YES' if T_ok else 'no'}"
                     f"  -> {'PASS: robustness falls while hidden attacks get relatively dearer' if (free_ok and T_ok) else 'not supported (two-sided; see CIs)'}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vanilla", required=True, help="contrast_results.json of vanilla LLaVA-1.5-7B")
    ap.add_argument("--m3", required=True, help="contrast_results.json of llava-m3")
    ap.add_argument("--attack-vanilla", default="")
    ap.add_argument("--attack-m3", default="")
    ap.add_argument("--hidden", default="thr", choices=["thr", "thrq"])
    ap.add_argument("--out", default="", help="write the report here as well")
    a = ap.parse_args()
    with open(a.vanilla, encoding="utf-8") as f:
        Rv = json.load(f)
    with open(a.m3, encoding="utf-8") as f:
        Rm = json.load(f)
    txt = forward_report(Rv, Rm)
    if a.attack_vanilla and a.attack_m3:
        with open(a.attack_vanilla, encoding="utf-8") as f:
            Av = json.load(f)
        with open(a.attack_m3, encoding="utf-8") as f:
            Am = json.load(f)
        txt += attack_report(Av, Am, a.hidden)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
