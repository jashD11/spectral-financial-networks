"""Part C2 on one setting (handout v2): plain against log-sum reweighted graphical lasso
at matched edge counts.

Setting: Erdos-Renyi network, diagonal-dominance Q (the Part A Q, fixed with Q_SEED),
N = 100, the same 20 data sets as Part A, eps = 1e-3. For each data set and each target
edge count k in TARGETS x |E|, lambda is found by bisection on log lambda, first for the
graphical lasso and then for the reweighted fit, which starts from the graphical lasso
solution at its matched lambda. Bisection stops when |edges - k| <= 1, or keeps the
closest fit after MAX_STEPS. Both fits are then scored by TP, FP, F1 and the course bias
on the true edges (and on the detected true edges).

Writes c2_matched.csv.
"""
import argparse

import numpy as np

import a_simulation as a
import estimators as es
import generators as g
import metrics as mt
from common import edges_of, pmap, write_csv

NETWORK, Q_METHOD, N = "er", "dominance", 100
EPS = 1e-3
TARGETS = (0.5, 1.0, 1.5)
MAX_STEPS = 30


def bisect(fit, k, lo, hi):
    """fit(lam) -> (edges, result). Edge count falls as lam rises. Returns the closest fit."""
    best = None
    llo, lhi = np.log(lo), np.log(hi)
    for step in range(MAX_STEPS):
        lam = float(np.exp(0.5 * (llo + lhi)))
        edges, res = fit(lam)
        if best is None or abs(edges - k) < abs(best[1] - k):
            best = (lam, edges, res, step + 1)
        if abs(edges - k) <= 1:
            break
        if edges > k:
            llo = np.log(lam)
        else:
            lhi = np.log(lam)
    return best


def job(seed):
    A0, Q0, _ = g.matched_precision(NETWORK, Q_METHOD, a.Q_SEED, a.P)
    _, S = g.sample(Q0, N, seed)
    iu = edges_of(a.P)
    true = A0[iu]
    E = int(true.sum())
    lmax = es.lambda_max(S)
    rows = []
    for t in TARGETS:
        k = int(round(t * E))

        def gl_fit(lam):
            e = es.glasso_path(S, [lam])[0]
            return int(es.adjacency(e["Q"])[iu].sum()), e

        lam_g, edges_g, e, steps_g = bisect(gl_fit, k, 1e-3 * lmax, lmax)

        def rw_fit(lam):
            Q, tr = es.reweighted(S, lam, EPS, e)
            return int(es.adjacency(Q)[iu].sum()), (Q, tr)

        lam_r, edges_r, (Qr, tr), steps_r = bisect(rw_fit, k, 1e-3 * lmax * EPS, 2.0 * lmax * EPS)
        inc = es.f_increases(tr["F0"], tr["iters"])
        for name, Q, lam, edges, steps, extra in (
                ("glasso", e["Q"], lam_g, edges_g, steps_g,
                 dict(admm_converged=e["info"]["converged"], mm_iters="", mm_converged="", budget_hit="", n_inc_rel="")),
                ("reweighted", Qr, lam_r, edges_r, steps_r,
                 dict(admm_converged=all(x["converged"] for x in tr["iters"]), mm_iters=len(tr["iters"]),
                      mm_converged=tr["converged"], budget_hit=tr["budget_hit"], n_inc_rel=inc[1]))):
            r = dict(seed=seed, target_frac=t, target=k, true_edges=E, estimator=name, lam=lam, lam_over_lmax=lam / lmax,
                     gap=edges - k, steps=steps)
            r.update(mt.support_metrics(es.adjacency(Q)[iu], true))
            r.update(mt.bias_metrics(Q, Q0))
            r.update(extra)
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    rows = [r for out in pmap(job, list(a.SEEDS), args.workers) for r in out]
    write_csv("c2_matched.csv", rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.3f}")
    print(d.groupby(["target_frac", "estimator"])[["edges", "gap", "tp", "fp", "f1", "bias", "bias_detected"]].mean().to_string())


if __name__ == "__main__":
    main()
