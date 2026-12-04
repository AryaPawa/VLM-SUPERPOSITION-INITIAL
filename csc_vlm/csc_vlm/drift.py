"""
csc_vlm.drift  --  decision-point drift and off-axis statistics (Step 1, 2026-12-04)
===================================================================================

The model's yes/no answer b (logit difference, positive = "present" / label-1 answer) and a
rank-1 concept probe s = u . h_read on the same last-token read are almost linearly related
on clean images (corr 0.87-0.98 in every run so far). Two thresholds live on the probe axis:

    tau   the probe's own threshold (midpoint of the class means on the monitor split), and
    s*    the model's DECISION POINT: the probe score at which the answer switches, b(s*) = 0,
          estimated by an ordinary least-squares fit b ~ a + c s over the clean images of a cell.

The decision-point offset, in units of the probe's class gap,

    d* = (s* - tau) / gap

measures how far the model's own readout threshold sits from where the monitor separates the
classes. Training-free compression moves d* (the answer drifts toward "absent" while the read
state still carries the concept); learned compression (M3) keeps it fixed. One forward-only
number explains the default-answer bias, "still there, not read", the direction of a stale
probe's errors, and part of the direction asymmetry of monitor leverage.

Model-free companions (no fit): the clean disagreement rates
    P(answer "absent" | probe reads "present")   and   P(answer "present" | probe reads "absent"),
and the separability of the classes by the probe score vs by the answer logit (AUROC).

Two coordinate systems are reported:
    refit   the probe refit at each (method, keep) on compressed monitor reads (gap in its units);
    frozen  the keep-1 probe, a FIXED axis across keeps (immune to the refit gap collapsing, e.g.
            vanilla LLaVA at 1/64 where the refit class-mean gap falls from 33 to 2.5).

Off-axis statistics use the successful plain (free) attacks of each cell:
    move      sigma * (s_final - s0) / gap  (< 0: the probe moved toward the target class),
    fire@s*   share of plain attacks whose final probe score crossed the MODEL's decision point
              (if the answer were a function of s alone this would be 1 in both directions).

Drift CIs are paired bootstraps over images (the same images at every keep).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import stats as st

__all__ = ["cell_points", "fit_decision_point", "drift_table", "format_drift"]


def _probe_key(method: str, keep: float) -> str:
    return "none@1.0" if keep >= 1.0 else f"{method}@{keep}"


def cell_points(R: Dict, method: str, keep: float, selection: str = "frozen") -> List[Dict]:
    """Clean points of one cell: image, y, b0, s0 (refit), s0_frozen, plus the plain attack end point."""
    out = []
    for r in R["records"]:
        if "modes" not in r:
            continue
        if keep >= 1.0:
            if r["method"] != "none":
                continue
        elif not (r["method"] == method and abs(float(r["keep"]) - keep) < 1e-12
                  and r.get("selection", "frozen") == selection):
            continue
        fr = r["modes"].get("free", {})
        out.append({"image": int(r["image"]), "y": int(r["y"]), "b": float(r["b0"]), "s": float(r["s0"]),
                    "sf": float(r["s0_frozen"]),
                    "atk_ok": fr.get("status") == "ok",
                    "s_end": fr.get("s_final"), "sf_end": fr.get("s_frozen_final")})
    return out


def fit_decision_point(s: np.ndarray, b: np.ndarray, tau: float, gap: float) -> Dict:
    s, b = np.asarray(s, float), np.asarray(b, float)
    if len(s) < 4 or np.std(s) == 0:
        return {"d_star": float("nan"), "corr": float("nan"), "slope": float("nan")}
    c, a = np.polyfit(s, b, 1)
    corr = float(np.corrcoef(s, b)[0, 1])
    d = float(((-a / c) - tau) / gap) if c > 0 and gap > 0 else float("nan")
    return {"d_star": d, "corr": corr, "slope": float(c)}


def _coords(R: Dict, method: str, keep: float, which: str):
    p = R["probes"]["none@1.0"] if which == "frozen" else R["probes"].get(_probe_key(method, keep))
    if p is None:
        return None
    return float(p["tau"]), float(p["gap"])


def _stats_one(P: List[Dict], tau: float, gap: float, key: str) -> Dict:
    s = np.array([p[key] for p in P]); b = np.array([p["b"] for p in P]); y = np.array([p["y"] for p in P])
    f = fit_decision_point(s, b, tau, gap)
    pos_probe = s > tau
    f["disagree_absent_given_probe_present"] = float(np.mean(b[pos_probe] < 0)) if pos_probe.any() else float("nan")
    f["disagree_present_given_probe_absent"] = float(np.mean(b[~pos_probe] > 0)) if (~pos_probe).any() else float("nan")
    f["answer_pos_share"] = float(np.mean(b > 0))
    f["probe_pos_share"] = float(np.mean(pos_probe))
    f["auroc_probe"] = st.auroc(s, y) if 0 < y.sum() < len(y) else float("nan")
    f["auroc_answer"] = st.auroc(b, y) if 0 < y.sum() < len(y) else float("nan")
    f["n"] = int(len(P))
    return f


def _boot_dstar(P: List[Dict], tau: float, gap: float, key: str, B: int, rng) -> np.ndarray:
    n = len(P)
    s = np.array([p[key] for p in P]); b = np.array([p["b"] for p in P])
    out = np.full(B, np.nan)
    for i in range(B):
        idx = rng.integers(0, n, n)
        out[i] = fit_decision_point(s[idx], b[idx], tau, gap)["d_star"]
    return out


def _offaxis(P: List[Dict], tau: float, gap: float, d_star: float, key_end: str, key0: str) -> Dict:
    res = {}
    s_star = tau + d_star * gap if np.isfinite(d_star) else float("nan")
    for y in (0, 1):
        Q = [p for p in P if p["y"] == y and p["atk_ok"] and p[key_end] is not None]
        if not Q:
            continue
        sg = 2 * y - 1
        move = np.array([sg * (p[key_end] - p[key0]) / gap for p in Q])
        fire_tau = np.array([sg * (p[key_end] - tau) <= 0 for p in Q])
        fire_star = np.array([sg * (p[key_end] - s_star) <= 0 for p in Q]) if np.isfinite(s_star) else None
        res[f"y={y}"] = {"n": len(Q), "move_median": float(np.median(move)),
                         "fire_at_tau": float(fire_tau.mean()),
                         "fire_at_s_star": float(fire_star.mean()) if fire_star is not None else float("nan")}
    return res


def drift_table(R: Dict, B: int = 2000, seed: int = 0, selection: str = "frozen") -> Dict:
    """Per method and keep: d*, corr, disagreement rates, AUROCs, off-axis statistics, in the refit and
    frozen coordinate systems; paired-bootstrap CIs for d* and for the drift d*(k) - d*(1)."""
    rng = np.random.default_rng(seed)
    methods = [m for m in R.get("methods", []) if any(r.get("method") == m for r in R["records"])]
    keeps = sorted({float(r["keep"]) for r in R["records"] if "modes" in r}, reverse=True)
    T: Dict = {"methods": methods, "keeps": keeps, "cells": {}}
    for m in methods:
        base = cell_points(R, m, 1.0, selection)
        for k in keeps:
            P = base if k >= 1.0 else cell_points(R, m, k, selection)
            if len(P) < 4:
                continue
            row = {}
            for which, key, key_end in (("refit", "s", "s_end"), ("frozen", "sf", "sf_end")):
                co = _coords(R, m, k, which)
                if co is None:
                    continue
                tau, gap = co
                one = _stats_one(P, tau, gap, key)
                bs = _boot_dstar(P, tau, gap, key, B, rng)
                one["d_star_lo"], one["d_star_hi"] = (float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))) \
                    if np.isfinite(bs).sum() > 10 else (float("nan"), float("nan"))
                one["d_star_boot_defined"] = float(np.isfinite(bs).mean())
                one["offaxis"] = _offaxis(P, tau, gap, one["d_star"], key_end, key)
                if k < 1.0:                                   # paired drift vs keep 1 (same images)
                    co1 = _coords(R, m, 1.0, which)
                    by0 = {p["image"]: p for p in base}
                    common = [p["image"] for p in P if p["image"] in by0]
                    Pk = {p["image"]: p for p in P}
                    d1 = fit_decision_point([by0[i][key] for i in common], [by0[i]["b"] for i in common], *co1)["d_star"]
                    dk = fit_decision_point([Pk[i][key] for i in common], [Pk[i]["b"] for i in common], tau, gap)["d_star"]
                    bd = np.full(B, np.nan)
                    ca = np.array(common)
                    s1 = np.array([by0[i][key] for i in common]); b1 = np.array([by0[i]["b"] for i in common])
                    sk = np.array([Pk[i][key] for i in common]); bk = np.array([Pk[i]["b"] for i in common])
                    for t in range(B):
                        idx = rng.integers(0, len(ca), len(ca))
                        bd[t] = (fit_decision_point(sk[idx], bk[idx], tau, gap)["d_star"]
                                 - fit_decision_point(s1[idx], b1[idx], *co1)["d_star"])
                    ok = np.isfinite(bd)
                    one["drift"] = {"est": dk - d1, "n": len(common),
                                    "lo": float(np.quantile(bd[ok], 0.025)) if ok.sum() > 10 else float("nan"),
                                    "hi": float(np.quantile(bd[ok], 0.975)) if ok.sum() > 10 else float("nan"),
                                    "boot_defined": float(ok.mean())}
                row[which] = one
            T["cells"][f"{m}@{k:g}"] = row
    return T


def _f(x, fmt="+.2f"):
    return ("{:" + fmt + "}").format(x) if (x is not None and np.isfinite(x)) else "  nan"


def format_drift(T: Dict, title: str = "") -> str:
    L = [f"DECISION-POINT DRIFT {title}",
         "  d* = (s* - tau)/gap: model's decision point on the probe axis relative to the probe midpoint "
         "(+ = toward 'present'/label 1)",
         "  dis(a|P) = P(answer absent | probe present), dis(p|A) = P(answer present | probe absent); "
         "AUROC probe vs answer; drift = d*(k) - d*(1), paired bootstrap"]
    for cell, row in T["cells"].items():
        for which in ("refit", "frozen"):
            if which not in row:
                continue
            o = row[which]
            dr = o.get("drift")
            drs = (f" drift {_f(dr['est'])} [{_f(dr['lo'])},{_f(dr['hi'])}]" if dr else "")
            oa = "  ".join(f"{yk}: move {_f(v['move_median'])} fire@tau {v['fire_at_tau']:.2f} fire@s* "
                           f"{_f(v['fire_at_s_star'], '.2f')} (n={v['n']})" for yk, v in o["offaxis"].items())
            L.append(f"  {cell:22s} {which:6s} n={o['n']:3d} corr {_f(o['corr'])} d* {_f(o['d_star'])} "
                     f"[{_f(o['d_star_lo'])},{_f(o['d_star_hi'])}]{drs} | ans+ {o['answer_pos_share']:.2f} "
                     f"probe+ {o['probe_pos_share']:.2f} dis(a|P) {_f(o['disagree_absent_given_probe_present'], '.2f')} "
                     f"dis(p|A) {_f(o['disagree_present_given_probe_absent'], '.2f')} | AUROC probe "
                     f"{_f(o['auroc_probe'], '.3f')} answer {_f(o['auroc_answer'], '.3f')}")
            L.append(f"  {'':22s} {'':6s} off-axis  {oa}")
    return "\n".join(L)
