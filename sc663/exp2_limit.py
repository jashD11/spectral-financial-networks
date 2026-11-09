"""Item 2: edge weights against 2 / (beta p) for large beta, real S.

Also evaluates Ying, Cardoso, Palomar (arXiv 2006.14925) Theorem 3.1: if
beta >= (2 + 2 sqrt 2)(p + 1)(s1 - s2), then w >= 1 / ((s1 - (p + 1) s2 + beta) p).
"""
import numpy as np

from sc663lib import kkt, load_real, solve_problem1, write_csv

rows = []
_, S, _ = load_real()
p = S.shape[0]
s1, s2 = float(np.max(np.diag(S))), float(S.min())
for beta in (30.0, 100.0, 1000.0):
    w, r = solve_problem1(S, beta=beta)
    pred = 2.0 / (beta * p)
    thr = (2 + 2 * np.sqrt(2)) * (p + 1) * (s1 - s2)
    bound = 1.0 / ((s1 - (p + 1) * s2 + beta) * p)
    ka, kz = kkt(S, w, beta * np.ones_like(w))
    rows.append(dict(beta=beta, predicted=pred, w_min=float(w.min()), w_median=float(np.median(w)),
                     w_max=float(w.max()), min_over_pred=float(w.min() / pred),
                     median_over_pred=float(np.median(w) / pred), max_over_pred=float(w.max() / pred),
                     zero_edges=int((w == 0).sum()), success=r["success"], status=r["status"], nit=r["nit"],
                     kkt_active=ka, ying_threshold=float(thr), ying_applies=bool(beta >= thr),
                     ying_bound=float(bound), w_min_ge_bound=bool(w.min() >= bound)))
    print(rows[-1], flush=True)
write_csv("exp2_limit.csv", rows)
