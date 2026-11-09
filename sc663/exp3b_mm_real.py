"""Item 3(b): l1 path and log-sum MM for Problem 1 on the real S."""
import argparse

import numpy as np

from exp3a_mm_synthetic import BETAS, EPSS, LAMS
from sc663lib import (F_increases, edges_of, kkt, load_real, logsum_mm, n_components, pmap,
                      solve_problem1, write_csv)


def within(w, same, thr):
    m = w > thr
    return float(same[m].mean()) if m.any() else float("nan")


def setup():
    _, S, sector = load_real()
    iu = edges_of(S.shape[0])
    same = sector[iu[0]] == sector[iu[1]]
    w0, r0 = solve_problem1(S)
    return S, same, w0, r0


def job(arg):
    eps, lam = arg
    S, same, w0, _ = setup()
    p = S.shape[0]
    w, tr = logsum_mm(S, lam, eps, w0)
    inc = F_increases(tr["F0"], tr["iters"])
    fit = dict(method="logsum", eps=eps, par=lam, edges=int((w > 0).sum()), edges_1e4=int((w > 1e-4).sum()),
               within=within(w, same, 0.0), within_1e4=within(w, same, 1e-4), comps=n_components(w, p),
               ever_disconnected=any(i["comps"] > 1 for i in tr["iters"]), mm_iters=len(tr["iters"]),
               mm_converged=tr["converged"], n_solves=len(tr["iters"]),
               n_fail=sum(not i["success"] for i in tr["iters"]), n_inc=inc[0], n_inc_rel=inc[1], max_inc=inc[2],
               kkt_active=tr["kkt"][0], kkt_zero_min=tr["kkt"][1])
    solves = [dict(method="logsum", eps=eps, par=lam, t=i["t"], F=i["F"], rel=i["rel"], comps=i["comps"],
                   success=i["success"], status=i["status"], nit=i["nit"], nfev=i["nfev"]) for i in tr["iters"]]
    return fit, solves


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    S, same, _, _ = setup()
    p = S.shape[0]
    fits, solves = [], []
    for beta in BETAS:
        w, r = solve_problem1(S, beta=beta)
        ka, kz = kkt(S, w, beta * np.ones_like(w))
        fits.append(dict(method="l1", eps="", par=beta, edges=int((w > 0).sum()), edges_1e4=int((w > 1e-4).sum()),
                         within=within(w, same, 0.0), within_1e4=within(w, same, 1e-4), comps=n_components(w, p),
                         ever_disconnected=False, mm_iters=0, mm_converged="", n_solves=1, n_fail=int(not r["success"]),
                         n_inc=0, n_inc_rel=0, max_inc=0.0, kkt_active=ka, kkt_zero_min=kz))
        solves.append(dict(method="l1", eps="", par=beta, t=0, F="", rel="", comps=fits[-1]["comps"], **r))
    out = pmap(job, [(e, l) for e in EPSS for l in LAMS], a.workers)
    write_csv("exp3b_fits.csv", fits + [f for f, _ in out])
    write_csv("exp3b_solves.csv", solves + [r for _, s in out for r in s])
