"""Step-1 (2026-12-04) fixes: pooled-mean invariance, OC_free*, direction split with false-alarm
baselines, decision-point drift, operator-invariant representation flag."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from csc_vlm.attack_diagnostics import corrected_slopes, free_star, per_direction  # noqa: E402
from csc_vlm.drift import drift_table, fit_decision_point  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. why G-PACK on inp_mean was degenerate
# --------------------------------------------------------------------------- #
def test_pool_preserves_global_mean_on_m3_grid():
    torch = pytest.importorskip("torch")
    from csc_vlm.compression import Run, build_plan
    n, D, T = 576, 8, 600
    runs = [Run(positions=list(range(10, 10 + n)), grid=(1, 24, 24))]
    emb = torch.randn(n, D, dtype=torch.float64)
    for keep in (0.25, 0.0625, 0.015625):
        plan = build_plan("pool", keep, T, runs, emb)
        car = plan.Wc.double() @ emb
        assert torch.allclose(car.mean(0), emb.mean(0), atol=1e-12), keep   # inp_mean is keep-invariant
        sizes = {int((plan.Wc[i] > 0).sum()) for i in range(plan.n_carriers)}
        assert len(sizes) == 1                                                  # equal kernel=stride groups


def test_invariant_rep_flag():
    from analyze_m3_contrast import invariant_reps
    same = {"auroc": {"0": 0.8, "3": 0.7}}
    R = {"capacity": {"pool": {"1": {"inp_mean": same, "span": {"auroc": {"0": 0.9, "3": 0.7}}},
                               "0.25": {"inp_mean": dict(same), "span": {"auroc": {"0": 0.85, "3": 0.7}}}}}}
    assert invariant_reps(R, "pool") == ["inp_mean"]


# --------------------------------------------------------------------------- #
# synthetic attack results
# --------------------------------------------------------------------------- #
def _mode(status, cost=None, **kw):
    d = {"status": status, "cost": cost}
    d.update(kw)
    return d


def _rec(i, y, keep, *, free, thr=None, thrq=None, slack0=1.0, slack0_q=1.0, slack0_f=1.0,
         b0=1.0, s0=1.0, s0f=1.0, method="pool", fires=False, s_final=None):
    m = {"free": free}
    if s_final is not None:
        m["free"]["s_final"] = s_final
        m["free"]["s_frozen_final"] = s_final
    m["free"].setdefault("fires", fires)
    m["free"].setdefault("fires_q", fires)
    m["free"].setdefault("fires_frozen", fires)
    m["thr"] = thr or _mode("ok", free.get("cost"))
    m["thrq"] = thrq or _mode("ok", free.get("cost"))
    return {"image": i, "y": y, "method": "none" if keep >= 1 else method, "keep": keep,
            "selection": "frozen", "actual_keep": keep, "modes": m, "slack0": slack0, "slack0_q": slack0_q,
            "slack0_frozen": slack0_f, "b0": b0, "s0": s0, "s0_frozen": s0f}


def test_free_star_takes_tightest_verified_flip():
    r = _rec(0, 1, 1.0, free=_mode("ok", 2.0, pgd_cost=1.8), thr=_mode("ok", 1.5), thrq=_mode("ok", 2.5))
    f = free_star(r)
    assert f["cost"] == 1.5 and f["source"] == "thr" and f["raw_free"] == 2.0
    r2 = _rec(1, 1, 1.0, free=_mode("failed", None), thr=_mode("ok", 3.0), thrq=_mode("prefired"))
    assert free_star(r2)["cost"] == 3.0
    r3 = _rec(2, 0, 1.0, free=_mode("prebroken", 0.0))
    assert free_star(r3)["cost"] == 0.0 and free_star(r3)["prebroken"]


def test_direction_split_and_false_alarm_baseline():
    recs = []
    for i in range(10):            # y=0: plain attacks fire; frozen tripwire also fires on every CLEAN image
        recs.append(_rec(i, 0, 1.0, free=_mode("ok", 1.0), thr=_mode("ok", 2.0), thrq=_mode("ok", 2.0),
                         fires=True, slack0_f=-1.0))
    for i in range(10, 20):        # y=1: plain attacks never fire, hidden attack free (T* = 1)
        recs.append(_rec(i, 1, 1.0, free=_mode("ok", 1.0), thr=_mode("ok", 1.0), thrq=_mode("ok", 1.0)))
    R = {"records": recs, "modes": ["free", "thr", "thrq"], "methods": []}
    P = per_direction(R)["none|frozen"]["1"]
    assert P["y=0"]["T*_thr"]["median"] == 2.0 and P["y=0"]["T*_thr"]["binding"] == 1.0
    assert P["y=1"]["T*_thr"]["median"] == 1.0 and P["y=1"]["T*_thr"]["binding"] == 0.0
    assert P["y=0"]["attack_fire_refit"]["p"] == 1.0 and P["y=1"]["attack_fire_refit"]["p"] == 0.0
    # the frozen tripwire "detects" every attack only because it fires on every clean image
    assert P["y=0"]["clean_fire_frozen"]["p"] == 1.0 and abs(P["y=0"]["excess_fire_frozen"]) < 1e-12


def test_corrected_slopes_use_free_star():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(30):
        c0 = float(np.exp(rng.normal()))
        for k in (1.0, 0.25, 0.0625):
            true = c0 * k ** 0.3                       # free* falls under compression: beta = +0.3
            # the raw free attack is 40 % too expensive at keep 1 only (keep-dependent optimiser error)
            raw = true * (1.4 if k == 1.0 else 1.0)
            # PGD (verified) recovers the true minimum at keep 1; OC_free* must use it
            fr = _mode("ok", raw, pgd_cost=(true if k == 1.0 else None))
            recs.append(_rec(i, i % 2, k, free=fr, thr=_mode("ok", true * 1.2), thrq=_mode("ok", true * 1.2)))
    R = {"records": recs, "modes": ["free", "thr", "thrq"], "methods": ["pool"]}
    s = corrected_slopes(R, "pool")
    assert abs(s["log_free_star"]["slope"] - 0.3) < 0.02
    assert abs(s["log_T*_thr"]["slope"]) < 0.02         # T* = 1.2 at every keep


# --------------------------------------------------------------------------- #
# decision-point drift
# --------------------------------------------------------------------------- #
def test_fit_decision_point():
    s = np.linspace(-5, 5, 50)
    out = fit_decision_point(s, 2.0 * (s - 1.0), tau=0.0, gap=4.0)
    assert abs(out["d_star"] - 0.25) < 1e-9 and out["corr"] > 0.999


def test_drift_table_recovers_shift_and_offaxis():
    rng = np.random.default_rng(1)
    recs, tau, gap = [], 0.0, 10.0
    shift = {1.0: 0.0, 0.0625: 8.0}                        # decision point moves by 0.8 gaps at 1/16
    for i in range(60):
        y = i % 2
        s = (5.0 if y else -5.0) + rng.normal(0, 3)
        for k, sh in shift.items():
            b = 0.5 * (s - (2.0 + sh)) + rng.normal(0, 0.2)    # s* = 2 + shift
            s_end = s - 0.4 * gap if y else s + 1.0 * gap      # hide attacks move the probe less
            recs.append(_rec(i, y, k, free=_mode("ok", 1.0), b0=b, s0=s, s0f=s, s_final=s_end))
    probe = {"tau": tau, "gap": gap}
    R = {"records": recs, "methods": ["pool"], "modes": ["free", "thr", "thrq"],
         "probes": {"none@1.0": probe, "pool@0.0625": probe}}
    T = drift_table(R, B=300)
    c1, c16 = T["cells"]["pool@1"]["refit"], T["cells"]["pool@0.0625"]["refit"]
    assert abs(c1["d_star"] - 0.2) < 0.05 and abs(c16["d_star"] - 1.0) < 0.05
    dr = c16["drift"]
    assert abs(dr["est"] - 0.8) < 0.05 and dr["lo"] > 0.6
    oa = c1["offaxis"]
    assert abs(oa["y=1"]["move_median"] + 0.4) < 1e-9 and abs(oa["y=0"]["move_median"] + 1.0) < 1e-9
    assert math.isclose(T["cells"]["pool@1"]["frozen"]["d_star"], c1["d_star"])


def test_rank1_tripwire_closed_form_matches_exact_solver():
    """Theory note (Step 1d): T_thr = 1 if c >= -rho else sqrt((1 + rho^2 + 2 rho c) / (1 - c^2))."""
    torch = pytest.importorskip("torch")
    from csc_vlm.attack import min_norm_point
    rng = np.random.default_rng(0)
    active = 0
    for _ in range(300):
        g = rng.normal(size=40); gs = rng.normal(size=40)
        c0 = rng.uniform(-0.99, 0.99)
        gs = c0 * g / np.linalg.norm(g) * np.linalg.norm(gs) + np.sqrt(1 - c0 ** 2) * gs
        m, a = rng.uniform(0.1, 5), rng.uniform(0.01, 5)
        _, n = min_norm_point(torch.tensor(np.stack([g, gs])), [m, -a], [False, False])
        free = m / np.linalg.norm(g)
        c = float(g @ gs / np.linalg.norm(g) / np.linalg.norm(gs))
        rho = (a / np.linalg.norm(gs)) / free
        T = 1.0 if c >= -rho else math.sqrt((1 + rho ** 2 + 2 * rho * c) / (1 - c ** 2))
        active += c < -rho
        assert abs(n / free - T) <= 1e-9 * T
    assert active > 10
