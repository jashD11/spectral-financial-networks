"""Item 3(a): l1 path and log-sum MM for Problem 1 on planted Laplacian graphs."""
import argparse

import numpy as np

from sc663lib import (F_increases, kkt, logsum_mm, n_components, planted_graph, pmap,
                      sample_laplacian, solve_problem1, write_csv)

P = 40
NS = (20, 100, 400)
SEEDS = range(10)
BETAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
LAMS = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
EPSS = (1e-3, 1e-2)


def support_row(w, truth, thr):
    est = w > thr
    tp, fp = int((est & truth).sum()), int((est & ~truth).sum())
    fn = int((~est & truth).sum())
    return dict(edges=int(est.sum()), tp=tp, fp=fp, tpr=tp / int(truth.sum()),
                fpr=fp / int((~truth).sum()), f1=2 * tp / max(2 * tp + fp + fn, 1))


def job(arg):
    seed, N = arg
    wt = planted_graph(seed, P)
    truth = wt > 0
    _, S = sample_laplacian(wt, N, seed, P)
    fits, solves = [], []
    w0 = None
    for beta in BETAS:
        w, r = solve_problem1(S, beta=beta)
        if beta == 0.0:
            w0 = w
        s = support_row(w, truth, 0.0)
        s4 = support_row(w, truth, 1e-4)
        ka, kz = kkt(S, w, beta * np.ones_like(w))
        fits.append(dict(method="l1", seed=seed, N=N, eps="", par=beta, true_edges=int(truth.sum()), **s,
                         edges_1e4=s4["edges"], tpr_1e4=s4["tpr"], fpr_1e4=s4["fpr"],
                         comps=n_components(w, P), ever_disconnected=False, mm_iters=0, mm_converged="",
                         n_solves=1, n_fail=int(not r["success"]), n_inc=0, n_inc_rel=0, max_inc=0.0,
                         kkt_active=ka, kkt_zero_min=kz))
        solves.append(dict(method="l1", seed=seed, N=N, eps="", par=beta, t=0, F="", rel="", comps=fits[-1]["comps"], **r))
    for eps in EPSS:
        for lam in LAMS:
            w, tr = logsum_mm(S, lam, eps, w0)
            s = support_row(w, truth, 0.0)
            s4 = support_row(w, truth, 1e-4)
            inc = F_increases(tr["F0"], tr["iters"])
            fits.append(dict(method="logsum", seed=seed, N=N, eps=eps, par=lam, true_edges=int(truth.sum()), **s,
                             edges_1e4=s4["edges"], tpr_1e4=s4["tpr"], fpr_1e4=s4["fpr"],
                             comps=n_components(w, P),
                             ever_disconnected=any(i["comps"] > 1 for i in tr["iters"]),
                             mm_iters=len(tr["iters"]), mm_converged=tr["converged"],
                             n_solves=len(tr["iters"]), n_fail=sum(not i["success"] for i in tr["iters"]),
                             n_inc=inc[0], n_inc_rel=inc[1], max_inc=inc[2],
                             kkt_active=tr["kkt"][0], kkt_zero_min=tr["kkt"][1]))
            for i in tr["iters"]:
                solves.append(dict(method="logsum", seed=seed, N=N, eps=eps, par=lam, t=i["t"], F=i["F"], rel=i["rel"],
                                   comps=i["comps"], success=i["success"], status=i["status"], nit=i["nit"], nfev=i["nfev"]))
    return fits, solves


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = pmap(job, [(s, N) for N in NS for s in SEEDS], a.workers)
    write_csv("exp3a_fits.csv", [r for f, _ in out for r in f])
    write_csv("exp3a_solves.csv", [r for _, s in out for r in s])
