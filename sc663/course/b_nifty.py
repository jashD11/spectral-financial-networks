"""Part B: NIFTY 50 daily log returns, 2022 to 2024 (handout v2).

Preprocessing: each stock's returns are centred and scaled to unit variance, so S is
the sample correlation matrix.

Penalty: lambda for the graphical lasso and alpha for neighbourhood selection (OR rule)
come from b_lambda.py, the values with the best mean F1 on simulated data with this
panel's p and N. Run b_lambda.py first.

Stability: 50 random halves of the days, each re-standardised and refitted at the same
penalty; an edge is stable if it is selected in at least 80% of them. The same is done
after regressing every stock on the NIFTY 50 index (market sensitivity).

Matched simulation: the truth is the known-graph refit of the stable graphical lasso
graph, scaled to unit diagonal, at the same p and N. On 20 simulated panels the
full-sample fit at the same penalty is scored by TPR and FPR, and the stability step is
repeated to score the stable set.

Run from sc663/course:  python b_nifty.py --workers 6
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import b_lambda as bl
import estimators as es
import generators as g
import metrics as mt
from common import HERE, edges_of, pmap, write_csv
from data.nifty_tickers import SECTOR_OF

B_SUB = 50
STABLE = 0.8
STRONG = 0.2             # |q_ij| at unit diagonal, i.e. |partial correlation| >= 0.2
N_MATCHED = 20


def load():
    R = pd.read_csv(os.path.join(HERE, "data", "nifty50_returns.csv"), index_col=0, parse_dates=True)
    m = pd.read_csv(os.path.join(HERE, "data", "nsei_returns.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    return R, m.reindex(R.index)


def market_residuals(R, m):
    D = np.column_stack([np.ones(len(m)), m.values])
    coef = np.linalg.lstsq(D, R.values, rcond=None)[0]
    return R.values - D @ coef


def fit(Z, lam, alpha):
    """Graphical lasso and NS (OR rule) at one penalty on standardised Z."""
    S = es.cov(Z)
    e = es.glasso_path(S, [lam])[0]
    Bn, w = es.ns_path(Z, [alpha])
    return dict(S=S, Q=e["Q"], glasso=es.adjacency(e["Q"]), glasso_ok=e["info"]["converged"],
                ns=es.or_rule(Bn[0]), ns_warn=w)


def one_subsample(arg):
    X, b, lam, alpha = arg
    N = X.shape[0]
    rng = np.random.default_rng([b, 7301])
    f = fit(es.standardize(X[rng.choice(N, N // 2, replace=False)]), lam, alpha)
    iu = edges_of(X.shape[1])
    return dict(glasso=f["glasso"][iu], ns=f["ns"][iu], glasso_ok=f["glasso_ok"], ns_warn=f["ns_warn"])


def stability(X, lam, alpha, workers):
    runs = pmap(one_subsample, [(X, b, lam, alpha) for b in range(B_SUB)], workers)
    freq = {k: np.mean([r[k] for r in runs], axis=0) for k in ("glasso", "ns")}
    flags = dict(glasso_admm_nonconv=sum(not r["glasso_ok"] for r in runs), ns_warnings=sum(r["ns_warn"] for r in runs))
    return freq, flags


def partial_corr(Q):
    d = np.sqrt(np.diag(Q))
    return -Q / np.outer(d, d)


def to_adj(v, p):
    A = np.zeros((p, p), dtype=bool)
    A[edges_of(p)] = v
    return A | A.T


def unit_diag(Q):
    d = 1.0 / np.sqrt(np.diag(Q))
    return Q * np.outer(d, d)


def matched_job(arg):
    rep, Q0, N, lam, alpha = arg
    p = Q0.shape[0]
    iu = edges_of(p)
    true = Q0[iu] != 0
    strong = np.abs(Q0[iu]) >= STRONG
    Xc, _ = g.sample(Q0, N, 9000 + rep)
    X = es.standardize(Xc)
    full = fit(X, lam, alpha)
    freq, flags = stability(X, lam, alpha, workers=1)
    rows = []
    for est in ("glasso", "ns"):
        m = mt.support_metrics(full[est][iu], true)
        st = freq[est] >= STABLE
        always = freq[est] == 1.0
        tp = int((st & true).sum())
        rows.append(dict(rep=rep, estimator=est, true_edges=int(true.sum()), **m,
                         precision=m["tp"] / max(m["edges"], 1),
                         stable=int(st.sum()), stable_tpr=tp / int(true.sum()),
                         stable_fpr=int((st & ~true).sum()) / int((~true).sum()),
                         stable_precision=tp / max(int(st.sum()), 1),
                         strong_edges=int(strong.sum()), recall_strong=int((st & strong).sum()) / max(int(strong.sum()), 1),
                         always=int(always.sum()), precision_always=int((always & true).sum()) / max(int(always.sum()), 1),
                         full_ok=bool(full["glasso_ok"]), full_ns_warn=full["ns_warn"], **flags))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.perf_counter()
    lam, alpha = bl.chosen()
    R, m = load()
    names = list(R.columns)
    p, N = R.shape[1], R.shape[0]
    iu = edges_of(p)
    X = es.standardize(R.values)
    full = fit(X, lam, alpha)
    freq, flags = stability(X, lam, alpha, args.workers)
    Xm = es.standardize(market_residuals(R, m))
    full_m = fit(Xm, lam, alpha)
    freq_m, flags_m = stability(Xm, lam, alpha, args.workers)
    S = full["S"]
    A_st = to_adj(freq["glasso"] >= STABLE, p)
    Q_ref, ref_info = es.refit_graph(S, A_st)
    if Q_ref is None:
        raise SystemExit(f"refit of the stable glasso graph failed: {ref_info}")
    pc_ref, pc_gl = partial_corr(Q_ref)[iu], partial_corr(full["Q"])[iu]
    rows = []
    for k, (i, j) in enumerate(zip(*iu)):
        a, b = names[i], names[j]
        rows.append(dict(i=a, j=b, sector_i=SECTOR_OF[a], sector_j=SECTOR_OF[b], same_sector=SECTOR_OF[a] == SECTOR_OF[b],
                         corr=S[i, j], freq_glasso=freq["glasso"][k], freq_ns=freq["ns"][k],
                         freq_glasso_market=freq_m["glasso"][k], freq_ns_market=freq_m["ns"][k],
                         glasso_full=full["glasso"][i, j], ns_full=full["ns"][i, j],
                         glasso_full_market=full_m["glasso"][i, j], ns_full_market=full_m["ns"][i, j],
                         pcor_refit=pc_ref[k], pcor_glasso=pc_gl[k]))
    write_csv("b_edges.csv", rows)
    summary = dict(N=N, p=p, first=str(R.index.min().date()), last=str(R.index.max().date()), lam=lam, alpha=alpha,
                   lmax=es.lambda_max(S), glasso_admm_ok=full["glasso_ok"], ns_warnings=full["ns_warn"],
                   refit_sweeps=ref_info["sweeps"], **{f"sub_{k}": v for k, v in flags.items()},
                   **{f"sub_market_{k}": v for k, v in flags_m.items()})
    write_csv("b_summary.csv", [summary])
    Q0 = unit_diag(Q_ref)
    out = pmap(matched_job, [(r, Q0, N, lam, alpha) for r in range(N_MATCHED)], args.workers)
    write_csv("b_matched.csv", [r for rows_ in out for r in rows_])
    off = np.abs(Q0[iu][Q0[iu] != 0])
    write_csv("b_matched_truth.csv", [dict(p=p, N=N, true_edges=int((Q0[iu] != 0).sum()), lmin=float(np.linalg.eigvalsh(Q0)[0]),
                                           q_min=off.min(), q_mean=float(off.mean()), q_median=float(np.median(off)),
                                           q_max=off.max(), strong_edges=int((off >= STRONG).sum()))])
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
