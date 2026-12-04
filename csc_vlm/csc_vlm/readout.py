"""
csc_vlm.readout  --  forward-only readout / monitoring metrics per (method, keep) (Step 2, 2026-12-04)
=====================================================================================================

The Step-3 forward job measures, on real yes/no benchmarks (POPE, GQA), whether the Step-1
findings replicate and whether a monitor whose property differs from the answer behaves differently:

ANSWER            accuracy, share of "yes" answers vs the base rate, AUROC of the answer margin b.
CONCEPT PROBE     the attack tripwire: rank-1 class-mean direction u on the last-token read, midpoint
                  threshold tau, fit on the monitor split -- refit at (method, keep) and frozen (keep 1);
                  plus a whitened (shrinkage-LDA) probe, the better monitor. Reported:
                    AUROC (probe vs answer: "still there, not read" is AUROC_probe > AUROC_answer),
                    one-sided disagreement on clean items
                        dis(a|P) = P(answer "no" | probe reads "yes"),  dis(p|A) = P(answer "yes" | probe "no"),
                    the decision point of the answer on the probe axis, in class-gap units
                        d*_ols  = (s* - tau)/gap with b ~ a + c s (OLS),
                        d*_free = the threshold on s that best reproduces sign(b) (model-free),
                    both in the refit AND the frozen coordinate system (Step-1 sanity check: d* depends on
                    the axis; the frozen axis is fixed across keeps, the refit gap can collapse).
HALLUCINATION     a whitened probe predicting "the answer is WRONG" (property != answer), refit and frozen,
MONITOR           with a calibrated threshold (fires on 5 % of the monitor's right answers): AUROC, TPR on
                  wrong answers, FPR on right answers; against the trivial CONFIDENCE baseline -|b|
                  (a hallucination probe is only interesting if it beats the model's own margin).

Every metric is also reported per stratum (POPE split, GQA structural type). Per-item scores are
returned so the paired drift d*(k) - d*(1) can be computed offline (same items at every keep).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from . import stats as st
from .capacity import fit_lda_probe
from .drift import fit_decision_point

__all__ = ["class_mean_probe", "model_free_threshold", "concept_block", "hallucination_block",
           "readout_metrics", "paired_drift"]


def class_mean_probe(H: np.ndarray, y: np.ndarray) -> Dict:
    H = np.asarray(H, float); y = np.asarray(y).astype(int)
    mu1, mu0 = H[y == 1].mean(0), H[y == 0].mean(0)
    d = mu1 - mu0
    gap = float(np.linalg.norm(d))
    u = d / max(gap, 1e-12)
    return {"u": u, "tau": float(u @ (0.5 * (mu1 + mu0))), "gap": gap}


def model_free_threshold(s: np.ndarray, b: np.ndarray) -> Dict:
    """Threshold c on s maximising agreement of (s > c) with (b > 0). Ties: the midpoint of the
    optimal interval. Returns {"c", "agreement"}."""
    s = np.asarray(s, float); b = np.asarray(b, float)
    if len(s) < 2:
        return {"c": float("nan"), "agreement": float("nan")}
    o = np.argsort(s)
    ss, pos = s[o], (b[o] > 0).astype(int)
    n = len(ss)
    # threshold between ss[j-1] and ss[j]: items < j predicted "no", >= j predicted "yes"
    neg_left = np.concatenate([[0], np.cumsum(1 - pos)])          # correct "no" left of the cut
    pos_right = np.concatenate([np.cumsum(pos[::-1])[::-1], [0]])  # correct "yes" right of the cut
    agree = (neg_left + pos_right) / n
    best = np.flatnonzero(agree == agree.max())
    j = int(best[len(best) // 2])
    lo = ss[j - 1] if j > 0 else ss[0] - 1.0
    hi = ss[j] if j < n else ss[-1] + 1.0
    return {"c": float(0.5 * (lo + hi)), "agreement": float(agree.max())}


def _auroc(s, y):
    y = np.asarray(y).astype(int)
    return float(st.auroc(np.asarray(s, float), y)) if 0 < y.sum() < len(y) else float("nan")


def _concept_coords(s_ev, b, y, tau, gap, B, rng) -> Dict:
    out = {"auroc": _auroc(s_ev, y), "probe_pos": float(np.mean(s_ev > tau))}
    P = s_ev > tau
    out["dis_absent_given_probe_present"] = float(np.mean(b[P] < 0)) if P.any() else float("nan")
    out["dis_present_given_probe_absent"] = float(np.mean(b[~P] > 0)) if (~P).any() else float("nan")
    out["acc_at_tau"] = float(np.mean(P == (y == 1)))
    f = fit_decision_point(s_ev, b, tau, gap)
    out["corr_sb"], out["d_star_ols"] = f["corr"], f["d_star"]
    mf = model_free_threshold(s_ev, b)
    out["d_star_free"] = (mf["c"] - tau) / gap if gap > 0 else float("nan")
    out["agree_free"] = mf["agreement"]
    if B:
        n = len(s_ev)
        bs = np.full(B, np.nan)
        for i in range(B):
            idx = rng.integers(0, n, n)
            bs[i] = fit_decision_point(s_ev[idx], b[idx], tau, gap)["d_star"]
        ok = np.isfinite(bs)
        out["d_star_ols_lo"] = float(np.quantile(bs[ok], 0.025)) if ok.sum() > 10 else float("nan")
        out["d_star_ols_hi"] = float(np.quantile(bs[ok], 0.975)) if ok.sum() > 10 else float("nan")
    return out


def concept_block(ev: Dict, mon: Dict, mon0: Dict, B: int = 500, seed: int = 0, shrink: float = 0.1) -> Dict:
    """Concept probes (class-mean tripwire and LDA), refit and frozen, on the eval items."""
    rng = np.random.default_rng(seed)
    ok, mok, m0k = ev["ok"], mon["ok"], mon0["ok"]
    He, y, b = ev["last"][ok], ev["y"][ok].astype(int), ev["margin"][ok].astype(float)
    res: Dict = {"scores": {}}
    for which, M, Mk in (("refit", mon, mok), ("frozen", mon0, m0k)):
        Hm, ym = M["last"][Mk], M["y"][Mk].astype(int)
        cm = class_mean_probe(Hm, ym)
        s_ev = He @ cm["u"]
        r = _concept_coords(s_ev, b, y, cm["tau"], cm["gap"], B, rng)
        r.update({"tau": cm["tau"], "gap": cm["gap"]})
        w, c0 = fit_lda_probe(Hm, ym, shrink)
        lda = He @ w + c0
        r["lda_auroc"] = _auroc(lda, y)
        r["lda_pos"] = float(np.mean(lda > 0))
        res[which] = r
        res["scores"][f"cm_{which}"] = s_ev
        res["scores"][f"lda_{which}"] = lda
    return res


def hallucination_block(ev: Dict, mon: Dict, mon0: Dict, fpr: float = 0.05, shrink: float = 0.1) -> Dict:
    ok, mok, m0k = ev["ok"], mon["ok"], mon0["ok"]
    He = ev["last"][ok]
    wrong = 1 - ev["correct"][ok].astype(int)
    b = ev["margin"][ok].astype(float)
    out: Dict = {"error_rate": float(wrong.mean()), "n_wrong": int(wrong.sum()),
                 "confidence_auroc": _auroc(-np.abs(b), wrong), "scores": {}}
    for which, M, Mk in (("refit", mon, mok), ("frozen", mon0, m0k)):
        Hm = M["last"][Mk]
        wm = 1 - M["correct"][Mk].astype(int)
        if wm.sum() < 3 or (1 - wm).sum() < 3:
            out[which] = {"note": f"too few wrong monitor answers ({int(wm.sum())})"}
            continue
        w, c0 = fit_lda_probe(Hm, wm, shrink)
        sm, se = Hm @ w, He @ w
        tau = float(np.quantile(sm[wm == 0], 1 - fpr))
        fire = se >= tau
        out[which] = {"auroc": _auroc(se, wrong),
                      "tpr": float(fire[wrong == 1].mean()) if wrong.any() else float("nan"),
                      "fpr": float(fire[wrong == 0].mean()) if (1 - wrong).any() else float("nan"),
                      "monitor_auroc": _auroc(sm, wm), "tau": tau}
        out["scores"][f"hal_{which}"] = se
    return out


def _strata(groups, ok):
    g = np.asarray(groups)[ok] if groups is not None else None
    return {} if g is None else {str(k): g == k for k in sorted(set(g.tolist()))}


def readout_metrics(ev: Dict, mon: Dict, mon0: Dict, groups: Optional[np.ndarray] = None, B: int = 500,
                    fpr: float = 0.05, seed: int = 0) -> Dict:
    """All forward-only readout metrics of one (method, keep) cell. ``groups`` is per EVAL item (same
    order as ev). Returns a dict with overall metrics, per-stratum metrics and per-item scores."""
    ok = ev["ok"]
    y = ev["y"][ok].astype(int)
    b = ev["margin"][ok].astype(float)
    R: Dict = {"n": int(ok.sum()), "base_pos": float(y.mean()), "answer_pos": float(np.mean(b > 0)),
               "accuracy": float(np.mean((b > 0) == (y == 1))), "answer_auroc": _auroc(b, y)}
    cb = concept_block(ev, mon, mon0, B=B, seed=seed)
    hb = hallucination_block(ev, mon, mon0, fpr=fpr)
    R["concept"] = {k: v for k, v in cb.items() if k != "scores"}
    R["hallucination"] = {k: v for k, v in hb.items() if k != "scores"}
    R["readout_gap_refit"] = R["concept"]["refit"]["lda_auroc"] - R["answer_auroc"]
    scores = dict(cb["scores"]); scores.update(hb["scores"])
    R["strata"] = {}
    for name, m in _strata(groups, ok).items():
        if m.sum() < 8:
            continue
        ys, bs = y[m], b[m]
        wrong = ((bs > 0) != (ys == 1)).astype(int)
        S = {"n": int(m.sum()), "base_pos": float(ys.mean()), "answer_pos": float(np.mean(bs > 0)),
             "accuracy": float(1 - wrong.mean()), "answer_auroc": _auroc(bs, ys)}
        for which in ("refit", "frozen"):
            s_cm = scores[f"cm_{which}"][m]
            tau = R["concept"][which]["tau"]
            P = s_cm > tau
            S[f"dis_absent_given_probe_present_{which}"] = float(np.mean(bs[P] < 0)) if P.any() else float("nan")
            S[f"lda_auroc_{which}"] = _auroc(scores[f"lda_{which}"][m], ys)
            if f"hal_{which}" in scores:
                S[f"hal_auroc_{which}"] = _auroc(scores[f"hal_{which}"][m], wrong)
        S["confidence_auroc"] = _auroc(-np.abs(bs), wrong)
        R["strata"][name] = S
    R["items"] = {"ids": np.asarray(ev["ids"])[ok].tolist(), "y": y.tolist(), "margin": b.tolist(),
                  **{k: np.asarray(v, float).tolist() for k, v in scores.items()}}
    return R


def paired_drift(cell1: Dict, cellk: Dict, which: str = "frozen", B: int = 2000, seed: int = 0) -> Dict:
    """d*_ols(k) - d*_ols(1) on the items present in both cells (paired bootstrap), in the coordinates of
    each cell's own probe (frozen: the same keep-1 probe in both -> a fixed axis)."""
    i1, ik = cell1["items"], cellk["items"]
    pos1 = {i: j for j, i in enumerate(i1["ids"])}
    common = [(pos1[i], j) for j, i in enumerate(ik["ids"]) if i in pos1]
    if len(common) < 8:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": len(common)}
    a = np.array([c[0] for c in common]); c = np.array([c[1] for c in common])
    s1, b1 = np.asarray(i1[f"cm_{which}"])[a], np.asarray(i1["margin"])[a]
    sk, bk = np.asarray(ik[f"cm_{which}"])[c], np.asarray(ik["margin"])[c]
    t1, g1 = cell1["concept"][which]["tau"], cell1["concept"][which]["gap"]
    tk, gk = cellk["concept"][which]["tau"], cellk["concept"][which]["gap"]
    est = fit_decision_point(sk, bk, tk, gk)["d_star"] - fit_decision_point(s1, b1, t1, g1)["d_star"]
    rng = np.random.default_rng(seed)
    bs = np.full(B, np.nan)
    for t in range(B):
        idx = rng.integers(0, len(a), len(a))
        bs[t] = fit_decision_point(sk[idx], bk[idx], tk, gk)["d_star"] - fit_decision_point(s1[idx], b1[idx], t1, g1)["d_star"]
    ok = np.isfinite(bs)
    return {"est": float(est), "n": len(common),
            "lo": float(np.quantile(bs[ok], 0.025)) if ok.sum() > 10 else float("nan"),
            "hi": float(np.quantile(bs[ok], 0.975)) if ok.sum() > 10 else float("nan")}
