"""Item 1: Problem 1 at beta equals Problem 1 at beta = 0 on S + (beta/2) I, real S."""
import numpy as np

from sc663lib import load_real, solve_problem1, write_csv

rows = []
_, S, _ = load_real()
p = S.shape[0]
for beta in (1.0, 10.0, 30.0):
    a, ra = solve_problem1(S, beta=beta)
    b, rb = solve_problem1(S + (beta / 2.0) * np.eye(p), beta=0.0)
    rows.append(dict(beta=beta, max_abs_w_diff=float(np.abs(a - b).max()),
                     edges_a=int((a > 0).sum()), edges_b=int((b > 0).sum()),
                     support_mismatch=int(((a > 0) != (b > 0)).sum()),
                     success_a=ra["success"], success_b=rb["success"],
                     nit_a=ra["nit"], nit_b=rb["nit"]))
    print(rows[-1], flush=True)
write_csv("exp1_identity.csv", rows)
