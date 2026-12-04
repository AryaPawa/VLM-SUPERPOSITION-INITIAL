"""
csc_vlm.m3_contrast  --  learned vs frozen compression, same operator (pipeline v3.3)
=====================================================================================

The decisive experiment of the 2026-11-13 strategic review. Two models with the
SAME architecture and the SAME pooling operator at the SAME budgets:

  * vanilla LLaVA-1.5-7B: never saw pooled inputs (the "frozen" regime of every
    earlier run -- information is removed, nothing is re-packed);
  * LLaVA-1.5-7B-M3 (Matryoshka, ICLR 2025): the same weights fine-tuned so that
    576 / 144 / 36 / 9 / 1 pooled visual tokens all work (the "learned" regime: the
    only regime in which "fewer carriers -> more features per carrier" CAN happen).

Both are run with ``pool`` on the LM-input embeddings (= M3's avg_pool2d after the
projector), contiguous positions, and LLaVA's pad-to-square preprocessing.

Forward-only quantities per (model, method, keep), all per image:
  Stage-0 metrics (unchanged)   accuracy, margin, refit / frozen last-token and span
                                probe AUROC, block PR, coverage;
  answer bias                   share of positive answers overall and by label;
  LM-input carriers             the compressed block the LM receives: mean carrier
                                (``inp_mean``), its participation ratio (``inp_pr``),
                                and a fixed-size carrier sample for the pooled
                                token d_eff;
  read-layer carrier sample     for the read-layer token d_eff;
  probe capacity                F_eff on inp_mean / span / last (csc_vlm.capacity),
                                refit and frozen, with CIs;
  packing indices               F_eff / N  and  rho_hat = F_eff / (N * d_eff_tok).

The attack half (OC_free, T_true in the patch leaf) is the unchanged pipeline-v3
``run_attack.py`` with ``--model llava-m3 --positions contiguous --pad-square``;
``scripts/analyze_m3_contrast.py`` pairs the two runs image by image.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

from . import stats as st
from .capacity import capacity, eligible_categories, token_d_eff
from .packing import TokenProjector, concept_geometry
from .stage0 import Stage0Config, Stage0VLM, keep_metrics, participation_ratio

__all__ = ["ContrastVLM", "run_contrast", "summarize_contrast", "CONTRAST_KEEPS", "CONTRAST_METHODS",
           "CAP_REPS", "GEOM_REPS", "MockContrast"]

CONTRAST_KEEPS = (1.0, 0.25, 0.0625, 0.015625)        # M3 scales 576 / 144 / 36 / 9 on a 24x24 grid
CONTRAST_METHODS = ("pool", "drop_random")            # learned operator + the unlearned-selection null
CAP_REPS = ("inp_mean", "span", "last")
GEOM_REPS = ("inp_blk", "read_blk", "span", "last")    # Step 2: concept-subspace overlap (packing)


class ContrastVLM(Stage0VLM):
    """Stage0VLM plus the LM-input carriers and multi-label targets."""

    def __init__(self, cfg: Stage0Config, images: List, labels: np.ndarray, Y: np.ndarray,
                 categories: Sequence[str], handle=None, pos_ids=None, neg_ids=None,
                 n_tok_sample: int = 16, block_proj: int = 0):
        super().__init__(cfg, images, labels, handle=handle, pos_ids=pos_ids, neg_ids=neg_ids)
        self.Y = np.asarray(Y).astype(int)
        if self.Y.shape[0] != len(images):
            raise ValueError("Y must have one row per image")
        self.categories = list(categories)
        self.n_tok_sample = int(n_tok_sample)
        # Step 2: random-projected, position-ordered carrier blocks for the packing geometry
        self.block_proj = int(block_proj)
        self._proj = None

    def describe(self) -> Dict:
        d = super().describe()
        d.update({"kind": "m3-contrast-v3.3", "n_categories": len(self.categories),
                  "n_tok_sample": self.n_tok_sample, "block_proj": self.block_proj})
        return d

    def one(self, i: int, method: str, keep: float) -> Dict:
        import torch
        from .compression import build_plan
        inp = self.inputs(i)
        rl = self.h.read_layer
        mth = "none" if keep >= 1.0 else method
        sc = self.scores(i, inp) if (mth == "drop_query") else None
        runs = self.h.visual_runs(inp)
        T = int(inp["input_ids"].shape[1])
        cap: Dict = {}

        def pf(e, rr):
            cap["emb"] = e.detach()
            return build_plan(mth, keep, T, rr, e, scores=sc, image_key=int(i), seed=self.cfg.seed)
        o = self.h.run(inp, pf, capture=(rl,), runs=runs)
        rec = self._metrics_from_run(i, o, keep_blk=True)
        plan = o["plan"]
        with torch.no_grad():
            emb = cap["emb"].float()
            car = (plan.Wc.float() @ emb).cpu().numpy().astype(np.float64)      # LM-input carriers [k, D]
        rec["inp_mean"] = car.mean(0)
        rec["inp_pr"] = participation_ratio(car)
        rng = np.random.default_rng([int(i), int(round(1e6 * keep)), 11])
        rec["inp_tok"] = self._sample_rows(car, rng)
        blk = rec.pop("_blk")
        rec["read_tok"] = self._sample_rows(blk, rng)
        if self.block_proj > 0:
            if self._proj is None:
                self._proj = TokenProjector(car.shape[1], self.block_proj, seed=1234)
            rec["inp_blk"] = self._proj(car)          # LM-input carriers, in plan order
            rec["read_blk"] = self._proj(blk)         # read-layer carrier rows, same projection
        return rec

    def _sample_rows(self, M: np.ndarray, rng) -> np.ndarray:
        """Fixed-size [n_tok_sample, D] sample (padded with nan when fewer carriers)."""
        n, D = M.shape
        out = np.full((self.n_tok_sample, D), np.nan)
        take = min(n, self.n_tok_sample)
        sel = rng.choice(n, take, replace=False) if n > take else np.arange(n)
        out[:take] = M[sel]
        return out


def _pos_share(pack: Dict) -> Dict:
    ok = pack["ok"]
    mg, y = pack["margin"][ok], pack["y"][ok]
    out = {"pos_share": float(np.mean(mg > 0)) if ok.any() else float("nan")}
    for lab in (0, 1):
        m = y == lab
        out[f"pos_share_y{lab}"] = float(np.mean(mg[m] > 0)) if m.any() else float("nan")
    return out


def _tok_matrix(pack: Dict, key: str) -> np.ndarray:
    ok = pack["ok"]
    X = pack[key][ok]                      # [n, s, D]
    return X.reshape(-1, X.shape[-1])


def run_contrast(coll, keeps=CONTRAST_KEEPS, methods=CONTRAST_METHODS, *, lam: float = 0.1,
                 B: int = 300, cap_thr: float = 0.75, cap_min_pos: int = 8, cap_probe: str = "lda",
                 verbose: bool = True) -> Dict:
    """Forward-only contrast run for ONE model. ``coll`` is a ContrastVLM (or MockContrast)."""
    keeps = sorted(set([1.0] + [float(k) for k in keeps]), reverse=True)
    R: Dict = {"version": "m3-contrast-v3.3", "keeps": keeps, "methods": [], "config": coll.describe(),
               "categories": list(coll.categories), "per_image": {}, "capacity": {}}
    mon0 = coll.collect("monitor", "none", 1.0)
    ev0 = coll.collect("eval", "none", 1.0)
    Y_mon0, Y_ev0 = coll.Y[mon0["ids"]], coll.Y[ev0["ids"]]
    elig = eligible_categories(Y_mon0[mon0["ok"]], Y_ev0[ev0["ok"]], cap_min_pos)
    R["eligible_categories"] = [int(c) for c in elig]
    R["eligible_names"] = [coll.categories[c] for c in elig]
    if verbose:
        print(f"[contrast] {len(elig)} eligible concepts (>= {cap_min_pos} pos/neg in both splits): "
              + ", ".join(R["eligible_names"][:12]) + (" ..." if len(elig) > 12 else ""))
    for method in methods:
        rows, per = [], []
        R["capacity"][method] = {}
        for keep in keeps:
            if keep >= 1.0:
                ev, mon = ev0, mon0
            else:
                ev = coll.collect("eval", method, keep)
                mon = coll.collect("monitor", method, keep)
            row = {"keep": keep}
            row.update(keep_metrics(ev, mon, mon0, lam=lam, B=B))
            row.update(_pos_share(ev))
            ok, mok, m0ok = ev["ok"], mon["ok"], mon0["ok"]
            row["inp_pr"] = float(np.nanmean(ev["inp_pr"][ok])) if ok.any() else float("nan")
            row["tok_d_eff_inp"] = token_d_eff(_tok_matrix(ev, "inp_tok"))
            row["tok_d_eff_read"] = token_d_eff(_tok_matrix(ev, "read_tok"))
            Y_ev, Y_mon = coll.Y[ev["ids"]][ok], coll.Y[mon["ids"]][mok]
            caps = {}
            for rep in CAP_REPS:
                c = capacity(mon[rep][mok], Y_mon, ev[rep][ok], Y_ev, cats=elig, thr=cap_thr,
                             probe=cap_probe, H0_mon=mon0[rep][m0ok], Y0_mon=Y_mon0[m0ok], B=B)
                caps[rep] = c
                row[f"cap_{rep}_n"] = c["n_decodable"]
                row[f"cap_{rep}_mean"] = c["mean_auroc"]
                row[f"cap_{rep}_lo"] = c["mean_auroc_lo"]
                row[f"cap_{rep}_hi"] = c["mean_auroc_hi"]
                row[f"cap_{rep}_n_frozen"] = c["n_decodable_frozen"]
                row[f"cap_{rep}_mean_frozen"] = c["mean_auroc_frozen"]
            N = row["n_carriers"]
            row["feff_per_carrier_inp"] = row["cap_inp_mean_n"] / N if N and np.isfinite(N) else float("nan")
            row["rho_hat_inp"] = (row["cap_inp_mean_n"] / (N * row["tok_d_eff_inp"])
                                  if N and np.isfinite(N) and row["tok_d_eff_inp"] > 0 else float("nan"))
            R["capacity"][method][f"{keep:g}"] = caps
            if "inp_blk" in ev:                           # Step 2: packing geometry
                R.setdefault("geometry", {}).setdefault(method, {})[f"{keep:g}"] = {
                    rep: concept_geometry(mon[rep][mok], Y_mon, ev[rep][ok], Y_ev, elig, thr=cap_thr,
                                          names=list(coll.categories))
                    for rep in GEOM_REPS if rep in ev}
                g = R["geometry"][method][f"{keep:g}"]
                for rep in g:
                    row[f"geo_{rep}_interference"] = g[rep]["interference"]
                    row[f"geo_{rep}_packing_ratio"] = g[rep]["packing_ratio"]
                    row[f"geo_{rep}_n_decodable"] = g[rep]["n_decodable"]
            rows.append(row)
            per.append({"keep": keep, "ids": ev["ids"].tolist(), "margin": ev["margin"].tolist(),
                        "actual_keep": ev["actual_keep"].tolist(), "correct": ev["correct"].tolist(),
                        "y": ev["y"].tolist(), "ok": ev["ok"].tolist()})
            if verbose:
                print(f"[contrast] {method:12s} keep={keep:.4f} N={N:5.0f} acc={row['accuracy']:.3f} "
                      f"pos={row['pos_share']:.2f} lastAUROC refit/frozen={row['last_auroc_refit']:.3f}/"
                      f"{row['last_auroc_frozen']:.3f} | cap(inp) n={row['cap_inp_mean_n']}/{len(elig)} "
                      f"mean={row['cap_inp_mean_mean']:.3f} frozen={row['cap_inp_mean_mean_frozen']:.3f} "
                      f"| cap(last) {row['cap_last_mean']:.3f} | inpPR={row['inp_pr']:.1f} "
                      f"d_eff_tok={row['tok_d_eff_inp']:.1f}", flush=True)
        R[method] = rows
        R["per_image"][method] = per
        R["methods"].append(method)
    R["summary"] = summarize_contrast(R, B=max(B, 1000))
    return R


def _retention(rows: List[Dict], key: str) -> Dict:
    base = rows[0][key]
    return {f"{r['keep']:g}": (r[key] / base if base and np.isfinite(base) and base > 0 else float("nan"))
            for r in rows}


def summarize_contrast(R: Dict, B: int = 1000) -> Dict:
    S: Dict = {"logmargin_slope": {}, "capacity_retention": {}, "notes": []}
    for m in R["methods"]:
        x, y, g = [], [], []
        for cell in R["per_image"][m]:
            for i, mg, ok, k in zip(cell["ids"], cell["margin"], cell["ok"], cell["actual_keep"]):
                if ok and np.isfinite(mg) and np.isfinite(k) and k > 0:
                    x.append(math.log(k)); y.append(math.log(abs(mg) + 1e-6)); g.append(i)
        S["logmargin_slope"][m] = st.paired_slope(np.array(x), np.array(y), np.array(g), B=B)
        S["capacity_retention"][m] = {rep: _retention(R[m], f"cap_{rep}_mean") for rep in CAP_REPS}
        S["capacity_retention"][m]["last_auroc_refit"] = _retention(R[m], "last_auroc_refit")
    for m in R["methods"]:                       # Step-1: flag operator-invariant representations
        cap = R["capacity"].get(m, {})
        for rep in CAP_REPS:
            vals = [cap[k][rep]["auroc"] for k in cap]
            if len(vals) >= 2 and all(all(abs(v[c] - vals[0][c]) <= 1e-9 for c in vals[0]) for v in vals[1:]):
                S["notes"].append(f"[{m}] '{rep}' is identical at every keep (operator-invariant: pooling with equal "
                                  f"groups preserves the global mean); capacity, F_eff/N and rho_hat on it carry no "
                                  f"information about compression.")
    k0 = R[R["methods"][0]][0]
    if k0.get("cap_inp_mean_n", 0) < 5:
        S["notes"].append("fewer than 5 concepts decodable from the LM-input block at keep=1: the "
                          "capacity measure has no headroom here; raise --n-images / lower --cap-thr.")
    if k0.get("accuracy", 1) < 0.6:
        S["notes"].append("uncompressed behaviour accuracy < 0.6: the behaviour concept is not measured.")
    return S


# --------------------------------------------------------------------------- #
# mock collector for the self-check (no torch)
# --------------------------------------------------------------------------- #
class MockContrast:
    """Synthetic collector with KNOWN effects. ``learned=True`` keeps the concepts
    decodable from the carriers at low keep (packing); ``learned=False`` loses them."""

    def __init__(self, learned: bool, d: int = 40, C: int = 12, n_eval: int = 160, n_monitor: int = 96,
                 seed: int = 0, n_tok_sample: int = 8):
        self.learned, self.d, self.C, self.seed = learned, d, C, seed
        self.n_eval, self.n_monitor, self.n_tok_sample = n_eval, n_monitor, n_tok_sample
        rng = np.random.default_rng(seed)
        N = n_eval + n_monitor
        self.Y = (rng.random((N, C)) < 0.4).astype(int)
        self.categories = [f"c{j}" for j in range(C)]
        self.labels = self.Y[:, 0]
        self.eval_idx, self.mon_idx = np.arange(n_eval), np.arange(n_eval, N)
        self.W = rng.standard_normal((C, d)) / np.sqrt(d)

    def describe(self):
        return {"kind": "mock-contrast", "learned": self.learned, "d": self.d}

    def collect(self, split, method, keep):
        idx = self.eval_idx if split == "eval" else self.mon_idx
        rng = np.random.default_rng(self.seed + int(1e6 * keep) + sum(map(ord, method)) + (7 if split == "eval" else 0))
        Y = self.Y[idx]
        n = len(idx)
        sig = 1.0 if (self.learned or keep >= 1.0) else keep ** 0.7
        signal = (2 * Y - 1) @ self.W
        inp_mean = sig * signal + 0.6 * rng.standard_normal((n, self.d))
        last = 0.8 * sig * signal + 0.6 * rng.standard_normal((n, self.d))
        k = max(1, int(round(keep * 64)))
        s = self.n_tok_sample
        inp_tok = np.full((n, s, self.d), np.nan)
        take = min(k, s)
        inp_tok[:, :take] = inp_mean[:, None, :] + rng.standard_normal((n, take, self.d))
        margin = 1.5 * sig * (2 * Y[:, 0] - 1) - (0 if self.learned else 0.6 * (1 - keep)) + 0.4 * rng.standard_normal(n)
        extra = {}
        if getattr(self, "with_blocks", False):
            extra = {"inp_blk": np.repeat(inp_mean, 2, axis=1), "read_blk": np.repeat(last, 2, axis=1)}
        return {**extra, "last": last, "span": last.copy(), "inp_mean": inp_mean, "inp_tok": inp_tok,
                "read_tok": inp_tok.copy(), "margin": margin, "inp_pr": np.full(n, min(k, 20) * 0.9),
                "correct": ((margin > 0) == (Y[:, 0] == 1)).astype(int), "y": Y[:, 0],
                "ok": np.ones(n, bool), "ids": np.asarray(idx), "n_carriers": np.full(n, k, float),
                "actual_keep": np.full(n, k / 64), "seq_len": np.full(n, 80 - 64 + k, float),
                "blk_pr": np.full(n, min(k, 20) * 0.8), "blk_pr_trim": np.full(n, min(k, 20) * 0.9)}
