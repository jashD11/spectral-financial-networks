"""Part B and the real-data half of C2: NIFTY 50 daily log returns, 2022 to 2024.

Preprocessing: each stock's returns are centred and scaled to unit variance, so S is
the sample correlation matrix. Penalties for glasso and NS are chosen on the full
sample by refit BIC and by 5-fold CV, as in Part A. Stability: 50 random subsamples of
N/2 days, each re-standardised and refitted at the full-sample CV penalty; an edge is
stable if it is selected in at least 80% of them. The same is done for the reweighted
glasso (eps = 1e-3) at its own full-sample CV penalty, and for glasso and NS after
regressing every stock on the NIFTY 50 index (market sensitivity).

Matched simulation: the truth is the known-graph refit of the stable glasso graph,
scaled to unit diagonal, at the same p and N. The whole procedure is rerun on 20
simulated panels and its stable sets are scored against that truth.

Run from sc663/course:  python b_nifty.py --workers 6
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import estimators as es
import generators as g
import glasso_admm as ga
from common import HERE, RESULTS, edges_of, pmap, write_csv
from data.nifty_tickers import SECTOR_OF

EPS = 1e-3
RW_FLOOR = 0.04          # lam / eps >= 0.046 lmax, the Part A grid for N >= 100
RW_FRACS = tuple(np.logspace(0.0, -5.0, 16))
B_SUB = 50
STABLE = 0.8
STRONG = 0.2             # |q_ij| at unit diagonal, i.e. |partial correlation| >= 0.2
N_MATCHED = 20
CV_SEED = 0


def load():
    R = pd.read_csv(os.path.join(HERE, "data", "nifty50_returns.csv"), index_col=0, parse_dates=True)
    m = pd.read_csv(os.path.join(HERE, "data", "nsei_returns.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    return R, m.reindex(R.index)


def market_residuals(R, m):
    D = np.column_stack([np.ones(len(m)), m.values])
    coef = np.linalg.lstsq(D, R.values, rcond=None)[0]
    return R.values - D @ coef


def rw_grid():
    return tuple(f for f in RW_FRACS if f / EPS >= RW_FLOOR)


def select(X, with_rw):
    """Full-sample fits and penalty choices. X is standardised (N x p)."""
    N = X.shape[0]
    S = es.cov(X)
    lmax = es.lambda_max(S)
    lams = np.array(es.FRACS) * lmax
    path = es.glasso_path(S, lams)
    bic = [es.bic_refit(S, es.adjacency(e["Q"]), N)[0] for e in path]
    splits = es.folds(N, CV_SEED)
    cv, cv_paths = es.cv_glasso(X, lams, splits)
    i_bic, i_cv = int(np.argmin(bic)), int(np.argmin(cv))
    a_max = es.ns_alpha_max(X)
    alphas = np.array(es.FRACS) * a_max
    B, ns_warn = es.ns_path(X, alphas)
    ns_bic = [es.ns_bic(X, b) for b in B]
    ns_cv, cv_warn = es.cv_ns(X, es.FRACS, a_max, splits)
    k_bic, k_cv = int(np.argmin(ns_bic)), int(np.argmin(ns_cv))
    out = dict(S=S, N=N, lmax=lmax, path=path, i_bic=i_bic, i_cv=i_cv, lam_bic=lams[i_bic], lam_cv=lams[i_cv],
               A_glasso_bic=es.adjacency(path[i_bic]["Q"]), A_glasso_cv=es.adjacency(path[i_cv]["Q"]),
               alpha_bic=alphas[k_bic], alpha_cv=alphas[k_cv], A_ns_bic=es.or_rule(B[k_bic]), A_ns_cv=es.or_rule(B[k_cv]),
               glasso_admm_ok=all(e["info"]["converged"] for e in path), ns_warnings=ns_warn + cv_warn,
               edge_index=dict(glasso_bic=i_bic, glasso_cv=i_cv, ns_bic=k_bic, ns_cv=k_cv))
    if with_rw:
        grid = rw_grid()
        fits = [es.reweighted(S, f * lmax, EPS, path[i_bic]) for f in grid]
        rbic = [es.bic_refit(S, es.adjacency(Q), N)[0] for Q, _ in fits]
        j_bic = int(np.argmin(rbic))
        scores = np.zeros(len(grid))
        for (tr, te), fold_path in zip(splits, cv_paths):
            Str, Ste = es.cov(X[tr]), es.cov(X[te], X[tr])
            for j, f in enumerate(grid):
                Q, _ = es.reweighted(Str, f * lmax, EPS, fold_path[i_cv])
                scores[j] += len(te) * ga.nll(Ste, Q)
        j_cv = int(np.argmin(scores))
        Q_cv, tr_cv = es.reweighted(S, grid[j_cv] * lmax, EPS, path[i_cv])
        out.update(rw_lam_bic=grid[j_bic] * lmax, rw_lam_cv=grid[j_cv] * lmax, rw_j_bic=j_bic, rw_j_cv=j_cv, rw_grid_size=len(grid),
                   Q_rw_bic=fits[j_bic][0], Q_rw_cv=Q_cv, rw_cv_trace=tr_cv,
                   A_rw_bic=es.adjacency(fits[j_bic][0]), A_rw_cv=es.adjacency(Q_cv))
    return out


def one_subsample(arg):
    X, b, lam_g, alpha, lam_rw = arg
    N = X.shape[0]
    rng = np.random.default_rng([b, 7301])
    Z = es.standardize(X[rng.choice(N, N // 2, replace=False)])
    S = es.cov(Z)
    e = es.glasso_path(S, [lam_g])[0]
    iu = edges_of(X.shape[1])
    out = dict(glasso=es.adjacency(e["Q"])[iu], glasso_ok=e["info"]["converged"])
    Bn, w = es.ns_path(Z, [alpha])
    out.update(ns=es.or_rule(Bn[0])[iu], ns_warn=w)
    if lam_rw is not None:
        Q, tr = es.reweighted(S, lam_rw, EPS, e)
        out.update(rw=es.adjacency(Q)[iu], rw_ok=bool(tr["converged"] and not tr["budget_hit"]))
    return out


def stability(X, sel, with_rw, workers):
    jobs = [(X, b, sel["lam_cv"], sel["alpha_cv"], sel["rw_lam_cv"] if with_rw else None) for b in range(B_SUB)]
    runs = pmap(one_subsample, jobs, workers)
    freq = {k: np.mean([r[k] for r in runs], axis=0) for k in (["glasso", "ns"] + (["rw"] if with_rw else []))}
    flags = dict(glasso_admm_nonconv=sum(not r["glasso_ok"] for r in runs), ns_warnings=sum(r["ns_warn"] for r in runs))
    if with_rw:
        flags["rw_not_ok"] = sum(not r["rw_ok"] for r in runs)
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
    rep, Q0, N = arg
    p = Q0.shape[0]
    iu = edges_of(p)
    true = Q0[iu] != 0
    Xc, _ = g.sample(Q0, N, 9000 + rep)
    X = es.standardize(Xc)
    sel = select(X, with_rw=False)
    freq, flags = stability(X, sel, with_rw=False, workers=1)
    strong = np.abs(Q0[iu]) >= STRONG
    rows = []
    for est in ("glasso", "ns"):
        st = freq[est] >= STABLE
        always = freq[est] == 1.0
        tp = int((st & true).sum())
        A_bic = sel[f"A_{est}_bic"][iu]
        tpb = int((A_bic & true).sum())
        rows.append(dict(rep=rep, estimator=est, true_edges=int(true.sum()), stable=int(st.sum()), stable_tp=tp,
                         precision=tp / max(int(st.sum()), 1), recall=tp / int(true.sum()),
                         strong_edges=int(strong.sum()), recall_strong=int((st & strong).sum()) / max(int(strong.sum()), 1),
                         always=int(always.sum()), precision_always=int((always & true).sum()) / max(int(always.sum()), 1),
                         bic_edges=int(A_bic.sum()), bic_precision=tpb / max(int(A_bic.sum()), 1), bic_recall=tpb / int(true.sum()),
                         cv_edges=int(sel[f"A_{est}_cv"][iu].sum()), **flags))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.perf_counter()
    R, m = load()
    names = list(R.columns)
    p, N = R.shape[1], R.shape[0]
    iu = edges_of(p)
    X = es.standardize(R.values)
    sel = select(X, with_rw=True)
    freq, flags = stability(X, sel, with_rw=True, workers=args.workers)
    Xm = es.standardize(market_residuals(R, m))
    sel_m = select(Xm, with_rw=False)
    freq_m, flags_m = stability(Xm, sel_m, with_rw=False, workers=args.workers)
    S = sel["S"]
    stable_g = freq["glasso"] >= STABLE
    A_st = to_adj(stable_g, p)
    Q_ref, ref_info = es.refit_graph(S, A_st)
    if Q_ref is None:
        raise SystemExit(f"refit of the stable glasso graph failed: {ref_info}")
    Q_glasso = sel["path"][sel["i_cv"]]["Q"]
    Q_ref_bic, _ = es.refit_graph(S, sel["A_glasso_bic"])
    pc = dict(refit=partial_corr(Q_ref)[iu], glasso_cv=partial_corr(Q_glasso)[iu],
              glasso_bic=partial_corr(sel["path"][sel["i_bic"]]["Q"])[iu], rw_cv=partial_corr(sel["Q_rw_cv"])[iu],
              rw_bic=partial_corr(sel["Q_rw_bic"])[iu], refit_glasso_bic=partial_corr(Q_ref_bic)[iu])
    rows = []
    for k, (i, j) in enumerate(zip(*iu)):
        a, b = names[i], names[j]
        rows.append(dict(i=a, j=b, sector_i=SECTOR_OF[a], sector_j=SECTOR_OF[b], same_sector=SECTOR_OF[a] == SECTOR_OF[b],
                         corr=S[i, j], freq_glasso=freq["glasso"][k], freq_ns=freq["ns"][k], freq_rw=freq["rw"][k],
                         freq_glasso_market=freq_m["glasso"][k], freq_ns_market=freq_m["ns"][k],
                         glasso_bic=sel["A_glasso_bic"][i, j], glasso_cv=sel["A_glasso_cv"][i, j], ns_bic=sel["A_ns_bic"][i, j],
                         ns_cv=sel["A_ns_cv"][i, j], rw_bic=sel["A_rw_bic"][i, j], rw_cv=sel["A_rw_cv"][i, j],
                         **{f"pcor_{k2}": v[k] for k2, v in pc.items()}))
    write_csv("b_edges.csv", rows)
    tr = sel["rw_cv_trace"]
    summary = dict(N=N, p=p, first=str(R.index.min().date()), last=str(R.index.max().date()), lmax=sel["lmax"],
                   lam_bic=sel["lam_bic"], lam_cv=sel["lam_cv"], i_bic=sel["i_bic"], i_cv=sel["i_cv"], grid_size=len(es.FRACS),
                   ns_k_bic=sel["edge_index"]["ns_bic"], ns_k_cv=sel["edge_index"]["ns_cv"],
                   rw_lam_bic=sel["rw_lam_bic"], rw_lam_cv=sel["rw_lam_cv"], rw_j_bic=sel["rw_j_bic"], rw_j_cv=sel["rw_j_cv"],
                   rw_grid_size=sel["rw_grid_size"], rw_cv_mm_iters=len(tr["iters"]), rw_cv_converged=tr["converged"],
                   rw_cv_budget=tr["budget_hit"], rw_cv_f_inc_rel=es.f_increases(tr["F0"], tr["iters"])[1],
                   glasso_admm_ok=sel["glasso_admm_ok"], ns_warnings=sel["ns_warnings"], refit_sweeps=ref_info["sweeps"],
                   market_lam_cv=sel_m["lam_cv"], market_alpha_cv=sel_m["alpha_cv"],
                   **{f"sub_{k}": v for k, v in flags.items()}, **{f"sub_market_{k}": v for k, v in flags_m.items()})
    write_csv("b_summary.csv", [summary])
    Q0 = unit_diag(Q_ref)
    out = pmap(matched_job, [(r, Q0, N) for r in range(N_MATCHED)], args.workers)
    write_csv("b_matched.csv", [r for rows_ in out for r in rows_])
    off = np.abs(Q0[iu][Q0[iu] != 0])
    write_csv("b_matched_truth.csv", [dict(p=p, N=N, true_edges=int((Q0[iu] != 0).sum()), lmin=float(np.linalg.eigvalsh(Q0)[0]),
                                           q_min=off.min(), q_median=float(np.median(off)), q_max=off.max())])
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
