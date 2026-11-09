"""Can the reweighted grid go below lam / eps = 0.2 lmax? Seed 0 of every setting.

Starts from plain glasso at its refit-BIC penalty, as the study does. For each eps it
fits the current lowest grid value, then the two next values of the same log grid
(lam / eps about 0.1 and 0.046 lmax). A fit is abandoned after LIMIT seconds and
smaller penalties for that eps are then skipped. The log is kept to justify the grid.
"""
import argparse
import signal
import time

import numpy as np

import a_simulation as a
import estimators as es
import generators as g
from common import edges_of, pmap
import metrics as mt

LIMIT = 120
OLD_MIN = 0.2       # the floor this probe was written to test, kept fixed so the log can be reproduced


class TooLong(Exception):
    pass


def _alarm(*_):
    raise TooLong


def extra_fracs(eps):
    return tuple(f for f in a.RW_FRACS if 0.04 <= f / eps < OLD_MIN)


def old_floor(eps):
    return [f for f in a.RW_FRACS if f / eps >= OLD_MIN][-1]


def fit_line(key, eps, f, S, N, start, Q0, true, iu, lmax, label):
    t = time.perf_counter()
    signal.alarm(LIMIT)
    try:
        Q, tr = es.reweighted(S, f * lmax, eps, start)
    finally:
        signal.alarm(0)
    secs = time.perf_counter() - t
    A = es.adjacency(Q)
    bic, info = es.bic_refit(S, A, N)
    m = mt.support_metrics(A[iu], true)
    admm = sum(x["iters"] for x in tr["iters"])
    return secs, (f"{key[0]:3s} {key[1]:12s} N={N:<3d} eps={eps:<6g} lam/eps={f / eps:<7.3g} {label:7s} t={secs:7.2f}s "
                  f"mm={len(tr['iters']):<3d} mm_conv={tr['converged']!s:5s} admm_total={admm:<7d} budget={tr['budget_hit']!s:5s} "
                  f"edges={m['edges']:<4d} f1={m['f1']:.3f} bic_refit={bic:.1f} refit_ok={info['ok']}")


def job(key):
    net, method, N, seed = key
    signal.signal(signal.SIGALRM, _alarm)
    _, Q0, _ = g.matched_precision(net, method, seed, a.P)
    A0 = g.graph(net, seed, a.P)
    X, S = g.sample(Q0, N, seed)
    iu = edges_of(a.P)
    true = A0[iu]
    lmax = es.lambda_max(S)
    path = es.glasso_path(S, np.array(es.FRACS) * lmax)
    i = int(np.argmin([es.bic_refit(S, es.adjacency(e["Q"]), N)[0] for e in path]))
    lines, extra_secs, abandoned = [], 0.0, 0
    for eps in a.EPSS:
        s, line = fit_line(key, eps, old_floor(eps), S, N, path[i], Q0, true, iu, lmax, "current")
        lines.append(line)
        for f in extra_fracs(eps):
            try:
                s, line = fit_line(key, eps, f, S, N, path[i], Q0, true, iu, lmax, "extra")
                extra_secs += s
                lines.append(line)
            except TooLong:
                abandoned += 1
                lines.append(f"{net:3s} {method:12s} N={N:<3d} eps={eps:<6g} lam/eps={f / eps:<7.3g} ABANDONED after {LIMIT}s; skipping smaller")
                break
    print("\n".join(lines), flush=True)
    return dict(key=key, extra_secs=extra_secs, abandoned=abandoned)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    keys = [(n, m, N, 0) for N in a.NS for n in g.NETWORKS for m in g.METHODS]
    t0 = time.perf_counter()
    out = pmap(job, keys, args.workers)
    print(f"\nwall time {time.perf_counter() - t0:.1f}s")
    for N in a.NS:
        rows = [d for d in out if d["key"][2] == N]
        print(f"N={N}: extra full-data fits take {np.mean([d['extra_secs'] for d in rows]):.1f}s per dataset on average; "
              f"abandoned fits {sum(d['abandoned'] for d in rows)}")
    print("A dataset also repeats these fits on 5 folds, so its added time is about 6 times the figure above.")


if __name__ == "__main__":
    main()
