"""One Part A data set, for a live demonstration (a few seconds).

Draws one data set from a fixed Part A Q and prints TPR, FPR and F1 for the graphical
lasso (own ADMM) and neighbourhood selection (OR rule) along the penalty grid: one
run's worth of the ROC curve in Figure 1.

    python demo_one.py                       # Erdos-Renyi, dominance, N = 100, seed 0
    python demo_one.py hub partial_orth 20 3
"""
import sys

import numpy as np

import a_simulation as a
import estimators as es
import generators as g
import metrics as mt
from common import edges_of


def main():
    net, method, N, seed = (sys.argv[1:] + ["er", "dominance", "100", "0"][len(sys.argv) - 1:])[:4]
    N, seed = int(N), int(seed)
    A0, Q0, _ = g.matched_precision(net, method, a.Q_SEED, a.P)
    X, S = g.sample(Q0, N, seed)
    iu = edges_of(a.P)
    true = A0[iu]
    print(f"{net}, {method}, p = {a.P}, N = {N}, data seed {seed}: {int(true.sum())} true edges")
    lams = np.array(es.FRACS) * es.lambda_max(S)
    path = es.glasso_path(S, lams)
    Z = es.standardize(X)
    B, _ = es.ns_path(Z, np.array(es.FRACS) * es.ns_alpha_max(Z))
    print(f"{'lam/lmax':>9} | {'glasso: edges  TPR   FPR   F1':>30} | {'NS: edges  TPR   FPR   F1':>26}")
    for k, f in enumerate(es.FRACS):
        mg = mt.support_metrics(es.adjacency(path[k]["Q"])[iu], true)
        mn = mt.support_metrics(es.or_rule(B[k])[iu], true)
        print(f"{f:9.3f} | {mg['edges']:13d} {mg['tpr']:5.2f} {mg['fpr']:5.2f} {mg['f1']:5.2f} | "
              f"{mn['edges']:9d} {mn['tpr']:5.2f} {mn['fpr']:5.2f} {mn['f1']:5.2f}")
    print("best F1 on the path: glasso {:.2f}, NS {:.2f}".format(
        max(mt.support_metrics(es.adjacency(e["Q"])[iu], true)["f1"] for e in path),
        max(mt.support_metrics(es.or_rule(b)[iu], true)["f1"] for b in B)))


if __name__ == "__main__":
    main()
