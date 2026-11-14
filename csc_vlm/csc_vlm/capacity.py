"""
csc_vlm.capacity  --  probe capacity: how many concepts are linearly decodable (v3.3)
=====================================================================================

The proposal's superposition pressure is rho = F_eff / (N * d_eff), with F_eff the
number of features the retained block still carries and d_eff the participation
ratio of the carrier covariance. Stage 0 measured only d_eff-like quantities (the
block participation ratio), which were null on Qwen and dominated by artifact
tokens on LLaVA. This module measures F_eff directly, as the proposal's family (c):

    probe capacity = number of binary visual concepts that a linear probe fit on
    the monitor split decodes on the eval split with AUROC >= ``thr``.

Concepts are the COCO category presences of a multi-label set
(``scripts/build_multilabel_dataset.py``); only categories with >= ``min_pos``
positives and negatives in BOTH splits are eligible, and the eligible set is fixed
across keeps and models (same images), so counts are comparable.

Representations: the mean LM-input carrier (the compressed block the LM receives,
post-projector, post-pool: the quantity the packing claim is about), the mean
read-layer carrier ("span"), and the last-token read ("last").

Probe: whitened class-mean direction (shrinkage LDA) w = (S + lam I)^-1 (mu1 - mu0),
solved through the Woodbury identity so it costs an n x n solve; lam is relative
to trace(S)/d (scale-free across models and layers). The ridge probe of stage0
(``fit_linear_probe``) is available as an alternative. A FROZEN variant fits the
probe on the keep-1 monitor reads and evaluates it on the compressed eval reads
(staleness across all concepts at once).

Reading the contrast (pre-registered in claude/m3-contrast-plan-2026-11-14.md):
  * learned packing: at keeps 1/16 and 1/64 the M3 model keeps a larger fraction of
    its keep-1 capacity / mean AUROC on the LM-input block than vanilla LLaVA-1.5
    with the identical pooling operator;
  * features per carrier F_eff / N and rho_hat = F_eff / (N * d_eff_tok) rise under
    compression for M3 and not (or less) for vanilla.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from . import stats as st
from .stage0 import fit_linear_probe, participation_ratio

__all__ = ["fit_lda_probe", "eligible_categories", "capacity", "token_d_eff"]

EPS = 1e-12


def fit_lda_probe(H: np.ndarray, y: np.ndarray, shrink: float = 0.1):
    """Whitened class-mean probe. w = (S + lam I)^-1 d, d = mu1 - mu0, S the pooled
    within-class covariance, lam = shrink * trace(S) / D. Bias at the midpoint of the
    projected class means. Woodbury: (lam I + Hc^T Hc / n)^-1 d =
    (d - Hc^T (n lam I + Hc Hc^T)^-1 Hc d) / lam."""
    H = np.asarray(H, float); y = np.asarray(y).astype(int)
    n, D = H.shape
    mu1, mu0 = H[y == 1].mean(0), H[y == 0].mean(0)
    d = mu1 - mu0
    Hc = H.copy()
    Hc[y == 1] -= mu1
    Hc[y == 0] -= mu0
    tr = float((Hc ** 2).sum()) / max(n, 1)                     # trace(S), S = Hc^T Hc / n
    lam = shrink * tr / D + EPS
    K = Hc @ Hc.T
    inner = np.linalg.solve(n * lam * np.eye(n) + K, Hc @ d)
    w = (d - Hc.T @ inner) / lam
    b = -float(w @ (0.5 * (mu1 + mu0)))
    return w, b


def eligible_categories(Y_mon: np.ndarray, Y_ev: np.ndarray, min_pos: int = 8) -> List[int]:
    """Categories with >= min_pos positives AND negatives in both splits."""
    out = []
    for c in range(Y_mon.shape[1]):
        for Y in (Y_mon, Y_ev):
            p = int(Y[:, c].sum()); q = int(len(Y) - p)
            if p < min_pos or q < min_pos:
                break
        else:
            out.append(c)
    return out


def _fit(H, y, probe, shrink):
    if probe == "lda":
        return fit_lda_probe(H, y, shrink)
    return fit_linear_probe(H, y, shrink)


def capacity(H_mon: np.ndarray, Y_mon: np.ndarray, H_ev: np.ndarray, Y_ev: np.ndarray, *,
             cats: Optional[Sequence[int]] = None, min_pos: int = 8, thr: float = 0.75,
             probe: str = "lda", shrink: float = 0.1, H0_mon: Optional[np.ndarray] = None,
             Y0_mon: Optional[np.ndarray] = None, B: int = 200, seed: int = 0) -> Dict:
    """Per-category eval AUROC of probes fit on the monitor split, the number decodable
    (AUROC >= thr), the mean AUROC with a bootstrap CI over eval images, and (if
    H0_mon is given) the same for FROZEN probes fit on the keep-1 monitor reads."""
    H_mon = np.asarray(H_mon, float); H_ev = np.asarray(H_ev, float)
    Y_mon = np.asarray(Y_mon).astype(int); Y_ev = np.asarray(Y_ev).astype(int)
    if cats is None:
        cats = eligible_categories(Y_mon, Y_ev, min_pos)
    cats = [int(c) for c in cats]
    out = {"categories": cats, "n_eligible": len(cats), "thr": thr, "probe": probe,
           "auroc": {}, "auroc_frozen": {}}
    if not cats:
        out.update({"n_decodable": 0, "mean_auroc": float("nan"), "mean_auroc_lo": float("nan"),
                    "mean_auroc_hi": float("nan"), "n_decodable_frozen": 0, "mean_auroc_frozen": float("nan")})
        return out
    S = np.zeros((len(cats), len(H_ev)))            # eval scores, refit probes
    S0 = np.zeros_like(S) if H0_mon is not None else None
    for j, c in enumerate(cats):
        w, b = _fit(H_mon, Y_mon[:, c], probe, shrink)
        S[j] = H_ev @ w + b
        if S0 is not None:
            Ym0 = Y_mon if Y0_mon is None else np.asarray(Y0_mon).astype(int)
            w0, b0 = _fit(H0_mon, Ym0[:, c], probe, shrink)
            S0[j] = H_ev @ w0 + b0
    au = np.array([st.auroc(S[j], Y_ev[:, c]) for j, c in enumerate(cats)])
    out["auroc"] = {str(c): float(a) for c, a in zip(cats, au)}
    out["n_decodable"] = int((au >= thr).sum())
    out["mean_auroc"] = float(au.mean())
    rng = np.random.default_rng(seed)
    n = len(H_ev)
    bs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        vals = []
        for j, c in enumerate(cats):
            yy = Y_ev[idx, c]
            if yy.min() == yy.max():
                continue
            vals.append(st.auroc(S[j, idx], yy))
        if vals:
            bs.append(np.mean(vals))
    out["mean_auroc_lo"] = float(np.quantile(bs, 0.025)) if bs else float("nan")
    out["mean_auroc_hi"] = float(np.quantile(bs, 0.975)) if bs else float("nan")
    if S0 is not None:
        au0 = np.array([st.auroc(S0[j], Y_ev[:, c]) for j, c in enumerate(cats)])
        out["auroc_frozen"] = {str(c): float(a) for c, a in zip(cats, au0)}
        out["n_decodable_frozen"] = int((au0 >= thr).sum())
        out["mean_auroc_frozen"] = float(au0.mean())
    else:
        out["n_decodable_frozen"] = None
        out["mean_auroc_frozen"] = float("nan")
    return out


def token_d_eff(tokens: np.ndarray, max_rows: int = 4096, seed: int = 0) -> float:
    """Participation ratio of a pooled set of carrier vectors [n_tok, D] (sub-sampled to
    max_rows rows for the SVD)."""
    T = np.asarray(tokens, float)
    T = T[np.isfinite(T).all(1)]
    if len(T) > max_rows:
        T = T[np.random.default_rng(seed).choice(len(T), max_rows, replace=False)]
    return participation_ratio(T)
