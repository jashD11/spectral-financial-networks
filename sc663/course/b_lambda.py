"""Part B step 1: choose the penalty from a simulation at the data's p and N (handout v2).

For each Part A setting (Erdos-Renyi and hub network, dominance and partial
orthogonalization Q, Q fixed with Q_SEED) at p and N equal to the NIFTY 50 panel, draw
20 data sets, standardise each variable, and fit the graphical lasso and neighbourhood
selection (OR rule) along one absolute grid LAMS. With standardised data S is a
correlation matrix, so the same lambda means the same thing on simulated and real data.

The chosen lambda (and NS alpha) maximises F1 averaged over all 80 data sets, pooling
the four settings because the shape of the real network is unknown. The best value
for each setting alone is also written, to show how much the choice depends on it.

Writes b_lambda.csv (one row per data set, estimator and grid value) and
b_lambda_choice.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

import a_simulation as a
import estimators as es
import generators as g
import metrics as mt
from common import HERE, edges_of, pmap, write_csv

LAMS = tuple(np.logspace(0.0, np.log10(0.005), 30))   # descending
SEEDS = range(20)


def panel_shape():
    R = pd.read_csv(os.path.join(HERE, "data", "nifty50_returns.csv"), index_col=0)
    return R.shape[1], R.shape[0]


def job(arg):
    net, method, seed, p, N = arg
    A0, Q0, _ = g.matched_precision(net, method, a.Q_SEED, p)
    Xc, _ = g.sample(Q0, N, seed)
    Z = es.standardize(Xc)
    S = es.cov(Z)
    iu = edges_of(p)
    true = A0[iu]
    rows = []
    path = es.glasso_path(S, np.array(LAMS))
    for k, e in enumerate(path):
        r = dict(network=net, q_method=method, seed=seed, estimator="glasso", k=k, lam=LAMS[k],
                 converged=e["info"]["converged"])
        r.update(mt.support_metrics(es.adjacency(e["Q"])[iu], true))
        rows.append(r)
    B, n_warn = es.ns_path(Z, np.array(LAMS))
    for k in range(len(LAMS)):
        r = dict(network=net, q_method=method, seed=seed, estimator="ns", k=k, lam=LAMS[k], converged=n_warn == 0)
        r.update(mt.support_metrics(es.or_rule(B[k])[iu], true))
        rows.append(r)
    return rows


def choose(d):
    """Pooled and per-setting best grid value by mean F1."""
    out = []
    pooled = d.groupby(["estimator", "k", "lam"])[["f1", "tpr", "fpr", "edges"]].mean().reset_index()
    for est, sub in pooled.groupby("estimator"):
        b = sub.loc[sub.f1.idxmax()]
        out.append(dict(estimator=est, scope="pooled", network="", q_method="", k=int(b.k), lam=b.lam, f1=b.f1,
                        tpr=b.tpr, fpr=b.fpr, edges=b.edges, grid_size=len(LAMS)))
    per = d.groupby(["estimator", "network", "q_method", "k", "lam"])[["f1", "tpr", "fpr", "edges"]].mean().reset_index()
    for (est, net, meth), sub in per.groupby(["estimator", "network", "q_method"]):
        b = sub.loc[sub.f1.idxmax()]
        out.append(dict(estimator=est, scope="setting", network=net, q_method=meth, k=int(b.k), lam=b.lam, f1=b.f1,
                        tpr=b.tpr, fpr=b.fpr, edges=b.edges, grid_size=len(LAMS)))
    return out


def chosen():
    """(lam_glasso, alpha_ns) from b_lambda_choice.csv."""
    from common import RESULTS
    c = pd.read_csv(os.path.join(RESULTS, "b_lambda_choice.csv"))
    c = c[c.scope == "pooled"].set_index("estimator")
    return float(c.loc["glasso", "lam"]), float(c.loc["ns", "lam"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    p, N = panel_shape()
    jobs = [(n, m, s, p, N) for n in g.NETWORKS for m in g.METHODS for s in SEEDS]
    rows = [r for out in pmap(job, jobs, args.workers) for r in out]
    write_csv("b_lambda.csv", rows)
    ch = choose(pd.DataFrame(rows))
    write_csv("b_lambda_choice.csv", ch)
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.4f}")
    print(pd.DataFrame(ch).to_string(index=False))


if __name__ == "__main__":
    main()
