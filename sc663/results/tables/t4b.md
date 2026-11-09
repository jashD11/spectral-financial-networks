| solver | max abs (inv Q - S) on diagonal | same, if the diagonal were penalised | off-diag KKT, active | off-diag KKT, zero | objective | edges |
|---|---|---|---|---|---|---|
| admm default (tol 1e-4, 1000 iters) | 2.8e-03 | 0.026 | 2.7e-04 | 0.0e+00 | -26.30640092 | 71 |
| admm study setting (tol 1e-6, 50000 iters) | 3.7e-05 | 0.026 | 3.7e-06 | 0.0e+00 | -26.30721147 | 71 |
| admm tight (tol 1e-8, 200000 iters) | 3.9e-07 | 0.026 | 3.8e-08 | 0.0e+00 | -26.30721157 | 71 |
| sklearn default (tol 1e-4, enet 1e-4) | 1.5e-06 | 0.026 | 9.5e-06 | 0.0e+00 | -26.30721156 | 71 |
| sklearn tight (tol 1e-10, enet 1e-10) | 4.3e-12 | 0.026 | 6.8e-12 | 0.0e+00 | -26.30721157 | 71 |
