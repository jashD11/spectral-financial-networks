"""Check our ADMM graphical lasso against scikit-learn on one example.

Example: Erdos-Renyi network, diagonal-dominance Q, N = 100, seed 0, at three
penalties. Writes results/check_sklearn.csv.
"""
import numpy as np
from sklearn.covariance import graphical_lasso

import estimators as es
import generators as g
import glasso_admm as ga
from common import edges_of, write_csv


def main():
    _, Q0, _ = g.matched_precision("er", "dominance", 0)
    N = 100
    _, S = g.sample(Q0, N, 0)
    iu = edges_of(S.shape[0])
    lmax = es.lambda_max(S)
    rows = []
    for frac in (0.1, 0.2, 0.4):
        lam = frac * lmax
        e = es.glasso_path(S, [lam])[0]
        Z = e["Q"]
        _, Qs = graphical_lasso(S, alpha=lam, tol=1e-10, enet_tol=1e-10, max_iter=2000)
        ours, theirs = Z[iu] != 0, np.abs(Qs[iu]) > 1e-8
        f_ours = ga.nll(S, Z) + lam * np.abs(Z[iu]).sum() * 2
        f_sk = ga.nll(S, Qs) + lam * np.abs(Qs[iu]).sum() * 2
        rows.append(dict(N=N, frac=frac, lam=lam, edges_ours=int(ours.sum()), edges_sklearn=int(theirs.sum()),
                         support_mismatch=int((ours != theirs).sum()), max_abs_diff=float(np.abs(Z - Qs).max()),
                         objective_rel_diff=float((f_ours - f_sk) / abs(f_sk)), admm_converged=e["info"]["converged"]))
    write_csv("check_sklearn.csv", rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
