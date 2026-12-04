"""
csc_vlm.attack_diagnostics  --  direction-split, optimiser-corrected attack analysis (Step 1, 2026-12-04)
=========================================================================================================

Why this exists (M3 analysis, claude/m3-results-analysis-2026-12-04.md)
-----------------------------------------------------------------------
Four defects of the pooled pipeline-v3 summaries (``attack_analysis``):

  1. DIRECTION MIX. Plain attacks toward the model's default answer (y = 1 -> "no" in the bottle
     task) essentially never trip the concept tripwire and cost nothing extra to hide (T = 1),
     while attacks away from it nearly always trip it (T ~ 1.3-2.2). Pooled medians of T, the
     "binding share" and incidental detection are therefore mostly the share of each direction.
     Under training-free compression the y = 1 images become prebroken, so the pooled numbers
     move with keep by COMPOSITION alone (Simpson). Everything is reported per direction here.
  2. NO FALSE-ALARM BASELINE. "Incidental detection" (the tripwire fires after a successful plain
     attack) is uninterpretable without the rate at which the same tripwire fires on the CLEAN
     image. A stale frozen probe that reads every compressed image as "present" "detects" 94 %
     of attacks. Clean firing rates (refit midpoint, calibrated, frozen) are reported per keep and
     direction, and detection is reported as the excess over them.
  3. NON-MINIMAL OC_free. Every verified successful flip, whatever its extra constraint, is an
     upper bound on the plain cost, so
            OC_free* = min(OC_free, OC_thr, OC_thrq, OC_eq, PGD cost)   (verified points only)
     and T* = OC_hidden / OC_free* >= 1 by construction. In LLaVA-M3 a hidden attack beat the
     plain attack in 40-54 % of images at keeps 1 and 1/4, and one plain attack failed where the
     hidden one succeeded; the raw T < 1 cases are optimiser error, not a monitor effect.
  4. OPTIMISER CONSISTENCY is reported explicitly (hidden < free, free failed while a hidden mode
     succeeded, PGD beat the min-norm point) per keep, because it is keep-dependent.

All functions are numpy-only and take the ``attack_results.json`` dict.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from . import stats as st

__all__ = ["free_star", "per_direction", "corrected_slopes", "analyze_directions", "format_directions"]

HIDDEN = ("thr", "thrq", "agree", "hal")
FLIP_MODES = ("free", "thr", "thrq", "eq", "agree", "hal")


def _ok_cost(mr: Dict) -> Optional[float]:
    if mr.get("status") == "ok" and mr.get("cost") is not None and float(mr["cost"]) > 0:
        return float(mr["cost"])
    return None


def free_star(rec: Dict) -> Dict:
    """Tightest verified upper bound on the plain (free) attack cost of one record.
    Returns {"cost": float or None, "source": mode name, "raw_free": float or None,
    "prebroken": bool}. A record whose plain attack is prebroken has cost 0."""
    M = rec.get("modes", {})
    fr = M.get("free", {})
    if fr.get("status") == "prebroken":
        return {"cost": 0.0, "source": "prebroken", "raw_free": 0.0, "prebroken": True}
    cands = []
    raw = _ok_cost(fr) if fr else None
    if raw is not None:
        cands.append((raw, "free"))
    pc = fr.get("pgd_cost") if fr else None
    if pc is not None and np.isfinite(pc) and pc > 0:
        cands.append((float(pc), "pgd"))
    for m in FLIP_MODES[1:]:
        c = _ok_cost(M.get(m, {})) if m in M else None
        if c is not None:
            cands.append((c, m))
    if not cands:
        return {"cost": None, "source": None, "raw_free": raw, "prebroken": False}
    c, src = min(cands)
    return {"cost": c, "source": src, "raw_free": raw, "prebroken": False}


def _cells(R: Dict):
    """(method, selection, keep) -> list of records, with the keep-1 baseline ('none') shared."""
    recs = [r for r in R["records"] if "modes" in r]
    base = [r for r in recs if r["method"] == "none"]
    out = {}
    for r in recs:
        if r["method"] == "none":
            continue
        out.setdefault((r["method"], r.get("selection", "frozen"), float(r["keep"])), []).append(r)
    methods = sorted({k[0] for k in out}) or ["none"]
    sels = sorted({k[1] for k in out}) or ["frozen"]
    for m in methods:
        for s in sels:
            if any(k[0] == m and k[1] == s for k in out):
                out[(m, s, 1.0)] = base
    if not out and base:
        out[("none", "frozen", 1.0)] = base
    return out


def _rate(v) -> Dict:
    v = [bool(x) for x in v if x is not None]
    n = len(v)
    return {"p": (sum(v) / n) if n else float("nan"), "n": n}


def per_direction(R: Dict) -> Dict:
    """Per (method|selection, keep, y): composition, clean false alarms, plain-attack firing,
    corrected T*, optimiser consistency."""
    modes = [m for m in R.get("modes", []) if m in HIDDEN]
    out: Dict = {}
    for (m, sel, k), recs in sorted(_cells(R).items(), key=lambda t: (t[0][0], t[0][1], -t[0][2])):
        blk = out.setdefault(f"{m}|{sel}", {}).setdefault(f"{k:g}", {})
        for y in (0, 1):
            ry = [r for r in recs if int(r["y"]) == y]
            if not ry:
                continue
            fs = [free_star(r) for r in ry]
            okf = [(r, f) for r, f in zip(ry, fs) if f["cost"] is not None and f["cost"] > 0]
            row = {"n": len(ry),
                   "prebroken": float(np.mean([f["prebroken"] for f in fs])),
                   "free_failed_raw": float(np.mean([r["modes"]["free"]["status"] == "failed" for r in ry])),
                   "free_star_missing": float(np.mean([f["cost"] is None for f in fs])),
                   # clean firing rates of each tripwire (the false-alarm baseline)
                   "clean_fire_refit": _rate([r.get("slack0") is not None and r["slack0"] <= 0 for r in ry]),
                   "clean_fire_calib": _rate([None if r.get("slack0_q") is None else r["slack0_q"] <= 0 for r in ry]),
                   "clean_fire_frozen": _rate([r.get("slack0_frozen") is not None and r["slack0_frozen"] <= 0
                                               for r in ry]),
                   "clean_fire_hal": _rate([None if r.get("slack0_hal") is None else r["slack0_hal"] <= 0 for r in ry])}
            okp = [r for r in ry if r["modes"]["free"]["status"] == "ok"]
            for key, fld in (("refit", "fires"), ("calib", "fires_q"), ("frozen", "fires_frozen"), ("hal", "fires_hal")):
                fire = _rate([r["modes"]["free"].get(fld) for r in okp])
                base = row[f"clean_fire_{key}"]["p"]
                row[f"attack_fire_{key}"] = fire
                row[f"excess_fire_{key}"] = (fire["p"] - base) if (np.isfinite(fire["p"]) and np.isfinite(base)) \
                    else float("nan")
            for hm in modes:
                Ts, raw_below = [], []
                pref = [r["modes"][hm]["status"] == "prefired" for r in ry if hm in r["modes"]]
                for r, f in okf:
                    c = _ok_cost(r["modes"].get(hm, {}))
                    if c is None:
                        continue
                    Ts.append(c / f["cost"])
                    rf = _ok_cost(r["modes"]["free"])
                    raw_below.append(rf is not None and c < rf * (1 - 1e-3))
                T = np.asarray(Ts)
                row[f"T*_{hm}"] = {"median": float(np.median(T)) if len(T) else float("nan"),
                                   "binding": float(np.mean(T > 1.05)) if len(T) else float("nan"),
                                   "n": int(len(T)),
                                   "prefired": float(np.mean(pref)) if pref else float("nan"),
                                   "raw_hidden_below_free": float(np.mean(raw_below)) if raw_below else float("nan")}
            # optimiser consistency
            hid_ok_free_fail = [r["modes"]["free"]["status"] == "failed" and
                                any(_ok_cost(r["modes"].get(h, {})) is not None for h in HIDDEN if h in r["modes"])
                                for r in ry]
            pb = [bool(r["modes"]["free"].get("pgd_beat")) for r in okp if r["modes"]["free"].get("pgd_beat") is not None]
            row["free_failed_hidden_ok"] = int(sum(hid_ok_free_fail))
            row["pgd_beat"] = float(np.mean(pb)) if pb else float("nan")
            row["free_star_source"] = {s: int(sum(f["source"] == s for f in fs))
                                       for s in ("free", "pgd") + FLIP_MODES[1:]}
            blk[f"y={y}"] = row
    return out


def _slope_rows(R: Dict, m: str, sel: str, y: Optional[int]):
    """Rows (image, log actual keep, log free*, {hm: log T*}) for one method/selection."""
    rows = []
    for (mm, ss, k), recs in _cells(R).items():
        if mm != m or ss != sel:
            continue
        for r in recs:
            if y is not None and int(r["y"]) != y:
                continue
            f = free_star(r)
            if f["cost"] is None or f["cost"] <= 0:
                continue
            lt = {}
            for hm in HIDDEN:
                c = _ok_cost(r["modes"].get(hm, {})) if hm in r["modes"] else None
                if c is not None:
                    lt[hm] = math.log(c / f["cost"])
            rows.append((int(r["image"]), math.log(float(r["actual_keep"])), math.log(f["cost"]), lt))
    return rows


def corrected_slopes(R: Dict, m: str, sel: str = "frozen", y: Optional[int] = None, B: int = 2000) -> Dict:
    """Paired within-image slopes of log OC_free* and log T* (beta > 0 = falls under compression)."""
    rows = _slope_rows(R, m, sel, y)
    out = {}
    if rows:
        g = np.array([r[0] for r in rows]); x = np.array([r[1] for r in rows]); lf = np.array([r[2] for r in rows])
        out["log_free_star"] = st.paired_slope(x, lf, g, B=B)
        for hm in HIDDEN:
            sub = [r for r in rows if hm in r[3]]
            if len(sub) >= 3:
                out[f"log_T*_{hm}"] = st.paired_slope(np.array([r[1] for r in sub]),
                                                      np.array([r[3][hm] for r in sub]),
                                                      np.array([r[0] for r in sub]), B=B)
    return out


def analyze_directions(R: Dict) -> Dict:
    D = {"per_direction": per_direction(R), "slopes": {}}
    for key in D["per_direction"]:
        m, sel = key.split("|")
        if m == "none":
            continue
        D["slopes"][key] = {"all": corrected_slopes(R, m, sel),
                            "y=0": corrected_slopes(R, m, sel, 0),
                            "y=1": corrected_slopes(R, m, sel, 1)}
    return D


def _fs(d) -> str:
    if not d or not np.isfinite(d.get("slope", np.nan)):
        return "   n/a          "
    star = "*" if (np.isfinite(d["lo"]) and (d["lo"] > 0 or d["hi"] < 0)) else " "
    return f"{d['slope']:+.2f}{star}[{d['lo']:+.2f},{d['hi']:+.2f}]"


def format_directions(D: Dict) -> str:
    L = ["[5] DIRECTION-SPLIT, OPTIMISER-CORRECTED (Step-1 diagnostics)",
         "  y=1: attack toward 'absent'/label-0 answer; y=0: toward 'present'/label-1 answer.",
         "  OC_free* = min over every verified flip (free, thr, thrq, eq, PGD); T* = OC_hidden / OC_free* >= 1.",
         "  fire: clean = tripwire fires on the CLEAN image (false-alarm baseline); atk = fires after a successful"
         " plain attack; exc = atk - clean."]
    for key, blk in D["per_direction"].items():
        L.append(f"  [{key}]")
        for k, by in blk.items():
            for yk, r in by.items():
                parts = [f"k={k:>8s} {yk} n={r['n']:2d} pre={r['prebroken']:.2f}"]
                for tw in ("refit", "calib", "frozen", "hal"):
                    c, a = r[f"clean_fire_{tw}"]["p"], r[f"attack_fire_{tw}"]["p"]
                    if not (np.isfinite(c) or np.isfinite(a)):
                        continue
                    parts.append(f"{tw}: clean {c:.2f} atk {a:.2f} exc {r[f'excess_fire_{tw}']:+.2f}")
                for hm in HIDDEN:
                    if f"T*_{hm}" in r:
                        q = r[f"T*_{hm}"]
                        parts.append(f"T*_{hm} {q['median']:.2f} bind {q['binding']:.2f} (n={q['n']}, "
                                     f"rawT<1 {q['raw_hidden_below_free']:.2f})")
                parts.append(f"pgd_beat {r['pgd_beat']:.2f} freeFail&hidOK {r['free_failed_hidden_ok']}")
                L.append("    " + " | ".join(parts))
    if D["slopes"]:
        L.append("  corrected paired slopes (beta>0: falls under compression; * = 95% CI excludes 0)")
        for key, sb in D["slopes"].items():
            for part, s in sb.items():
                L.append(f"    [{key} {part:3s}] log OC_free* {_fs(s.get('log_free_star'))}  "
                         + "  ".join(f"log T*_{hm} {_fs(s.get(f'log_T*_{hm}'))}" for hm in HIDDEN))
    return "\n".join(L)
