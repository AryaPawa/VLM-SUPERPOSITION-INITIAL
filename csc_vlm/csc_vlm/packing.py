"""
csc_vlm.packing  --  concept-subspace overlap on the compressed visual tokens (Step 2, 2026-12-04)
=================================================================================================

Packing ("more features per carrier") is a property of a SET of concept directions, not of one
vector pair (team critique; theory note section 4). The v3.3 statistic (probe capacity on the MEAN
pooled carrier) was invalid for pooling: equal kernel=stride groups preserve the global mean.
This module measures the geometry on the compressed BLOCK itself.

Block representation
    Each of the k carriers [k, D] is projected with one fixed Gaussian matrix R [D, p] / sqrt(p)
    (Johnson-Lindenstrauss: inner products preserved to ~1/sqrt(p)) and the k projected tokens are
    concatenated in plan order -> x in R^{k p}. Positions are kept (a pooled grid is ordered), so a
    linear probe can read WHERE a concept is. k p = 576 * 128 = 73,728 at keep 1 is cheap in the
    dual (n x n) formulation.

Concept geometry (one shared metric per representation)
    S = total covariance of the monitor-split blocks, lam = shrink * trace(S) / dim,
    d_c = mean(x | c present) - mean(x | c absent),   w_c = (S + lam I)^-1 d_c   (Woodbury),
    G_cc' = d_c^T (S + lam I)^-1 d_c'     (Mahalanobis Gram of the concept directions),
    cos_cc' = G_cc' / sqrt(G_cc G_c'c').
    Reported over the concepts DECODABLE at this keep (eval AUROC of w_c >= thr):
      interference  iota = mean_{c != c'} |cos_cc'|,
      effective rank r_eff = (sum lambda)^2 / sum lambda^2 of the cos matrix (= number of decodable
                     concepts when they are orthogonal; smaller = shared directions),
      packing ratio  r_eff / n_decodable,
      label overlap  mean |corr(y_c, y_c')| on the same images (identical across keeps and models:
                     the baseline the geometry must be compared against).
    Packing under compression means iota rises and r_eff / n_decodable falls as keep falls. The
    pre-registered contrast is the M3 - vanilla difference of [iota(k) - iota(1)] with a bootstrap
    over concepts (same concepts, same images, so label co-occurrence cancels).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from . import stats as st

__all__ = ["TokenProjector", "concept_geometry", "geometry_contrast"]


class TokenProjector:
    """Fixed per-token random projection D -> p, then flatten [k, p] -> k p (float32)."""

    def __init__(self, D: int, p: int = 128, seed: int = 1234):
        self.D, self.p, self.seed = int(D), int(p), int(seed)
        rng = np.random.default_rng(seed)
        self.R = (rng.standard_normal((self.D, self.p)) / np.sqrt(self.p)).astype(np.float32)

    def __call__(self, carriers: np.ndarray) -> np.ndarray:
        C = np.asarray(carriers, np.float32)
        if C.ndim != 2 or C.shape[1] != self.D:
            raise ValueError(f"carriers must be [k, {self.D}], got {C.shape}")
        return (C @ self.R).reshape(-1)


def _shared_solve(Hc: np.ndarray, V: np.ndarray, lam: float) -> np.ndarray:
    """(lam I + Hc^T Hc / n)^-1 V for V [dim, C], via the n x n Woodbury identity."""
    n = Hc.shape[0]
    K = Hc @ Hc.T
    inner = np.linalg.solve(n * lam * np.eye(n) + K, Hc @ V)
    return (V - Hc.T @ inner) / lam


def _eff_rank(M: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh((M + M.T) / 2), 0, None)
    s = ev.sum()
    return float(s * s / (ev ** 2).sum()) if s > 0 else float("nan")


def _offdiag_abs_mean(M: np.ndarray) -> float:
    C = M.shape[0]
    if C < 2:
        return float("nan")
    return float(np.abs(M[~np.eye(C, dtype=bool)]).mean())


def concept_geometry(H_mon: np.ndarray, Y_mon: np.ndarray, H_ev: np.ndarray, Y_ev: np.ndarray,
                     cats: Sequence[int], shrink: float = 0.1, thr: float = 0.75,
                     names: Optional[List[str]] = None) -> Dict:
    H_mon = np.asarray(H_mon, np.float64); H_ev = np.asarray(H_ev, np.float64)
    Y_mon = np.asarray(Y_mon).astype(int); Y_ev = np.asarray(Y_ev).astype(int)
    cats = [int(c) for c in cats]
    n, dim = H_mon.shape
    mu = H_mon.mean(0)
    Hc = H_mon - mu
    lam = shrink * float((Hc ** 2).sum()) / max(n, 1) / dim + 1e-12
    Dm = np.stack([H_mon[Y_mon[:, c] == 1].mean(0) - H_mon[Y_mon[:, c] == 0].mean(0) for c in cats], 1)  # [dim, C]
    W = _shared_solve(Hc, Dm, lam)                                   # [dim, C]
    G = Dm.T @ W                                                     # Mahalanobis Gram [C, C]
    dg = np.sqrt(np.clip(np.diag(G), 1e-300, None))
    cos = G / np.outer(dg, dg)
    S_ev = H_ev @ W
    au = np.array([st.auroc(S_ev[:, j], Y_ev[:, c]) if 0 < Y_ev[:, c].sum() < len(Y_ev) else np.nan
                   for j, c in enumerate(cats)])
    dec = np.flatnonzero(au >= thr)
    Ysub = Y_mon[:, cats].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.corrcoef(Ysub.T) if len(cats) > 1 else np.ones((1, 1))
    lc = np.nan_to_num(lc)
    out = {"categories": cats, "names": [names[c] for c in cats] if names else None, "dim": int(dim),
           "auroc": au.tolist(), "decodable": dec.tolist(), "n_decodable": int(len(dec)),
           "mean_auroc": float(np.nanmean(au)) if len(au) else float("nan"),
           "cos": cos.tolist(),
           "interference_all": _offdiag_abs_mean(cos), "label_overlap_all": _offdiag_abs_mean(lc)}
    if len(dec) >= 2:
        cs = cos[np.ix_(dec, dec)]
        out.update({"interference": _offdiag_abs_mean(cs), "eff_rank": _eff_rank(cs),
                    "packing_ratio": _eff_rank(cs) / len(dec),
                    "label_overlap": _offdiag_abs_mean(lc[np.ix_(dec, dec)])})
    else:
        out.update({"interference": float("nan"), "eff_rank": float("nan"), "packing_ratio": float("nan"),
                    "label_overlap": float("nan")})
    return out


def _interf_change(cos1: np.ndarray, cosk: np.ndarray, idx: np.ndarray) -> float:
    a = cos1[np.ix_(idx, idx)]; b = cosk[np.ix_(idx, idx)]
    return _offdiag_abs_mean(b) - _offdiag_abs_mean(a)


def geometry_contrast(gv1: Dict, gvk: Dict, gm1: Dict, gmk: Dict, B: int = 2000, seed: int = 0) -> Dict:
    """[iota_M3(k) - iota_M3(1)] - [iota_van(k) - iota_van(1)] over the concepts decodable at keep 1 in
    BOTH models (all-concept cos matrices; same category order), with a bootstrap over concepts."""
    cats = gv1["categories"]
    if cats != gm1["categories"] or cats != gvk["categories"] or cats != gmk["categories"]:
        raise ValueError("geometry_contrast: category lists differ")
    common = np.array(sorted(set(gv1["decodable"]) & set(gm1["decodable"])), int)
    if len(common) < 3:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_concepts": int(len(common))}
    cv1, cvk, cm1, cmk = (np.asarray(g["cos"]) for g in (gv1, gvk, gm1, gmk))

    def stat(idx):
        return _interf_change(cm1, cmk, idx) - _interf_change(cv1, cvk, idx)
    est = stat(common)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        idx = np.unique(rng.choice(common, len(common), replace=True))
        if len(idx) >= 3:
            bs.append(stat(idx))
    return {"est": float(est), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
            "n_concepts": int(len(common)), "m3_change": float(_interf_change(cm1, cmk, common)),
            "van_change": float(_interf_change(cv1, cvk, common))}
