"""Time one N = 20 dataset of item 5 fit by fit, largest penalty first.

A fit is abandoned after 100 s; smaller penalties for that eps are then skipped.
"""
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import glasso_admm as ga  # noqa: E402
from sc663lib import edges_of, sample_precision, signed_er_precision  # noqa: E402
import exp5_reweighted_glasso as e5  # noqa: E402

LIMIT = 100


class TooLong(Exception):
    pass


def alarm(*_):
    raise TooLong


signal.signal(signal.SIGALRM, alarm)
P, N, seed = 40, 20, 0
Q0 = signed_er_precision(seed, P)
_, S = sample_precision(Q0, N, seed)
iu = edges_of(P)
lmax = float(np.abs(S[iu]).max())
gid, pen = ga._toeplitz_groups(P, 1)

best = None
t0 = time.perf_counter()
for f in sorted(e5.PLAIN_FRACS, reverse=True):
    t = time.perf_counter()
    signal.alarm(LIMIT)
    try:
        Z, U, info = ga.solve(S, f * lmax, P, 1, gid=gid, penalize=pen, **e5.ADMM)
    except TooLong:
        print(f"plain frac={f:.4g} ABANDONED after {LIMIT}s", flush=True)
        break
    signal.alarm(0)
    b = ga.bic(S, Z, N)
    print(f"plain frac={f:.4g} t={time.perf_counter() - t:.2f}s admm_iters={info['iters']} conv={info['converged']} "
          f"edges={ga.n_edges(Z)} bic={b:.1f}", flush=True)
    if best is None or b < best[0]:
        best = (b, Z, U, f)
print(f"plain total {time.perf_counter() - t0:.1f}s; BIC picks frac={best[3]:.4g}", flush=True)
_, Zb, Ub, _ = best

for eps in e5.EPSS:
    t1 = time.perf_counter()
    for f in sorted(e5.RW_FRACS, reverse=True):
        t = time.perf_counter()
        signal.alarm(LIMIT)
        try:
            Q, tr = ga.reweighted(S, f * lmax, eps, Zb, Ub, gid, pen, **e5.ADMM)
        except TooLong:
            print(f"eps={eps} frac={f:.4g} ABANDONED after {LIMIT}s; skipping smaller", flush=True)
            break
        signal.alarm(0)
        its = [x["iters"] for x in tr["iters"]]
        print(f"eps={eps} frac={f:.4g} t={time.perf_counter() - t:.2f}s mm={len(its)} mm_conv={tr['converged']} "
              f"admm_total={sum(its)} admm_max={max(its)} admm_nonconv={sum(not x['converged'] for x in tr['iters'])} "
              f"edges={ga.n_edges(Q)} bic={ga.bic(S, Q, N):.1f}", flush=True)
    print(f"eps={eps} total {time.perf_counter() - t1:.1f}s", flush=True)
print(f"ALL DONE {time.perf_counter() - t0:.1f}s", flush=True)
