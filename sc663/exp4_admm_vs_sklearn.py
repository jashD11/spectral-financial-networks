"""Item 4: paper2_ticc toeplitz_admm at w = 1 against sklearn GraphicalLasso, p = 40."""
import json
import os
import warnings

import numpy as np
from sklearn.covariance import GraphicalLasso
from sklearn.exceptions import ConvergenceWarning

from sc663lib import RESULTS, edges_of, load_toeplitz_admm, sample_precision, signed_er_precision, write_csv

P, N, SEED, FRAC = 40, 400, 0, 0.2
ta = load_toeplitz_admm()
Q0 = signed_er_precision(SEED, P)
X, S = sample_precision(Q0, N, SEED)
iu = edges_of(P)
lmax = float(np.abs(S[iu]).max())
lam = FRAC * lmax
gid, pen = ta._toeplitz_groups(P, 1)


def diag(Q):
    C = np.linalg.inv(Q)
    R = C - S
    off = ~np.eye(P, dtype=bool)
    act = (Q != 0) & off
    return dict(diag_resid=float(np.abs(np.diag(R)).max()),
                diag_resid_if_penalised=float(np.abs(np.diag(R) - lam).max()),
                off_active_viol=float(np.abs(R[act] - lam * np.sign(Q[act])).max()) if act.any() else 0.0,
                off_zero_viol=float(max(np.abs(R[off & ~act]).max() - lam, 0.0)),
                objective=float(np.sum(S * Q) - np.linalg.slogdet(Q)[1] + lam * np.abs(Q[off]).sum()),
                edges=int(np.count_nonzero(Q[iu])))


admm = {}
for name, kw in (("admm default (tol 1e-4, 1000 iters)", {}),
                 ("admm study setting (tol 1e-6, 50000 iters)", dict(tol=1e-6, max_iter=50000)),
                 ("admm tight (tol 1e-8, 200000 iters)", dict(tol=1e-8, max_iter=200000))):
    admm[name] = ta.solve_toeplitz_graphical_lasso(S, lam, P, 1, gid=gid, penalize=pen, **kw)

skl = {}
caught = {}
for name, kw in (("sklearn default (tol 1e-4, enet 1e-4)", dict()),
                 ("sklearn tight (tol 1e-10, enet 1e-10)", dict(tol=1e-10, enet_tol=1e-10, max_iter=5000))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = GraphicalLasso(alpha=lam, assume_centered=True, **kw).fit(X)
    assert np.allclose(m.covariance_.diagonal(), np.diag(S))
    skl[name] = m.precision_
    caught[name] = dict(n_iter=int(m.n_iter_), convergence_warning=any(issubclass(x.category, ConvergenceWarning) for x in w))

rows = []
for an, A in admm.items():
    for sn, B in skl.items():
        a, b = A[iu] != 0, B[iu] != 0
        rows.append(dict(admm=an, sklearn=sn, max_abs_Q_diff=float(np.abs(A - B).max()),
                         both=int((a & b).sum()), admm_only=int((a & ~b).sum()), sklearn_only=int((~a & b).sum()),
                         jaccard=float((a & b).sum() / max((a | b).sum(), 1)),
                         sklearn_n_iter=caught[sn]["n_iter"], sklearn_conv_warning=caught[sn]["convergence_warning"]))
        print(rows[-1], flush=True)
write_csv("exp4_compare.csv", rows)
out = dict(p=P, N=N, seed=SEED, lam=lam, lam_over_lmax=FRAC, S_equals_sklearn_empirical=True,
           **{k: diag(v) for k, v in {**admm, **skl}.items()})
os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "exp4_diagnostics.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
