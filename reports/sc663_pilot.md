# SC663 pilot 2: does l1 sparsify the Laplacian-constrained learner, and does log-sum reweighting fix it?

Branch `sc663/pilot2`, created from `proposal/part2` (c829324). All new code is in `sc663/`. No file that existed before this pilot was changed. The work is committed on this branch only, and is not merged or pushed. Date of runs: 2026-11-10.

**How numbers are tagged.** `[now: tX]` means computed in this pilot and printed in `sc663/results/tables/tX.md`, built from the CSV files named beside each table. `[now: file]` names a results file directly. `[scoping]` is `reports/sc663_scoping.md`. `[Ying]` is Ying, Cardoso, Palomar, arXiv 2006.14925. `[COURSE]` is `sc663_project_AUT2026.pdf`. Tables carry their tag in the line above them, and it covers every number in the table.

Reference paper: Ying, Cardoso, Palomar, "Does the l1-norm learn a sparse graph under Laplacian constrained graphical models?", arXiv 2006.14925.

## Verdicts

| Item | Question | Verdict |
|---|---|---|
| (i) | Is Problem 1 with beta the same as beta = 0 on S + (beta/2) I? | **Yes.** Largest weight difference 2.09e-11 over beta in {1, 10, 30}, no support mismatch [now: t1]. |
| (ii) | Does every weight tend to 2/(beta p)? | **Yes in direction, but slowly.** At beta = 1000 weights lie between 0.957 and 1.106 times the prediction. At beta = 30 they lie between 0.011 and 3.875 times it [now: t2]. |
| (iii) synthetic | Does log-sum restore sparsity on Problem 1? | **Yes for N = 100 and 400, with lam chosen using the truth. No clear gain at N = 20.** Best F1 at N = 400 is 0.955 against 0.598 at beta = 0, and at N = 100 it is 0.803 against 0.585. At N = 20 it is 0.462 (SE 0.024) against 0.443 (SE 0.015), with TPR falling from 0.619 to 0.447 [now: t3a_best]. It breaks down at lam >= 1. |
| (iii) real S | Same question on real data | **Sparser, yes. Better is not shown, because there is no ground truth.** Edges fall from 920 at the start to 156 at lam = 0.1, eps = 1e-3, staying connected [now: t3b_ls, t3b_l1]. 7 of 20 fits hit the 50-iteration cap [now: t3_flags]. |
| (iv) | Does reweighted glasso reduce bias without losing F1? | **Yes at N = 400. Qualified at N = 100. Not determined at N = 20.** See section 5. At N = 20 the apparent win comes from BIC failing, and picking the sparsest and the densest ends of the grid. |
| (v) | Does the ADMM agree with sklearn? | **Yes on support, and on Q once ADMM is tightened.** 71 edges in both, Jaccard 1.000, in all 6 comparisons. Largest Q difference 4.55e-3 at the study tolerance, 0.329 at the ADMM default tolerance [now: t4]. One example only. |

**Does l1 sparsify Problem 1?** No. Edges never fell as beta rose: 0 of 270 grid steps on synthetic data [now: t3a_mono]. On real S the edge count rises from 920 at beta = 0 to the complete graph, 4,656, at beta = 30 [now: t3b_l1].

## Departures from the brief, and additions

1. **Fourth thread variable.** `.venv` numpy uses Apple Accelerate, which the three requested variables do not control, so `VECLIB_MAXIMUM_THREADS=1` is also set.
2. **Item 5 penalty grid was cut.** A first full run was stopped by hand after about 56 minutes and saved nothing. A timing run on one dataset (N = 20, seed 0) then found fits at lam / eps = 0.1 lmax did not finish within 100 s, for both eps values [now: `sc663/results/exp5_timing_probe.log`]. Here lam / eps is the penalty on an entry currently at zero, and lmax is the largest off-diagonal of abs(S). The reweighted grid therefore keeps only lam / eps >= 0.2 lmax: 12 of 16 grid values for eps = 1e-3, down to 2.15e-4 lmax, and 9 of 16 for eps = 1e-2, down to 2.15e-3 lmax. This affects the N = 20 result (section 5).
3. **Iteration budget.** Each reweighted fit stops after 500,000 ADMM iterations in total. It was never reached [now: t5_flags].
4. **Added: best-F1 view for item 5** (`t5_oracle`). It uses the truth, is not available in practice, and is reported only because BIC behaves badly at small N.
5. **Reweighted glasso starts from plain glasso at the plain-BIC lambda**, warm in both primal and dual. At N = 20 that start is almost empty.
6. **Item 6 reweighted fit uses 1e-2 lmax**, inside the item 5 grid, since the originally planned 1e-3 lmax with eps = 1e-2 is in the slow zone.

## 1. Identity check

The identity holds algebraically: adding beta/2 to each diagonal entry of S adds beta to every q_l = S_ii + S_jj - 2 S_ij. Numerically, on the real S (p = 97):

[now: t1, from `exp1_identity.csv`]

| beta | max abs weight diff | edges, Problem 1 at beta | edges, beta = 0 on S + (beta/2) I | support mismatches | L-BFGS-B success (both) | iterations (both) |
|---|---|---|---|---|---|---|
| 1 | 1.02e-14 | 1547 | 1547 | 0 | True / True | 71 / 71 |
| 10 | 2.09e-11 | 4059 | 4059 | 0 | True / True | 53 / 53 |
| 30 | 6.05e-12 | 4656 | 4656 | 0 | True / True | 35 / 35 |

**Consequence.** l1 only shifts S by a multiple of the identity. It adds the same amount to every edge's linear term, so it cannot act as a per-edge sparsity device.

## 2. Large-beta limit

[now: t2, from `exp2_limit.csv`]

| beta | 2/(beta p) | min w | median w | max w | min / pred | median / pred | max / pred | zero edges | success |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 6.873e-04 | 7.811e-06 | 6.046e-04 | 2.663e-03 | 0.011 | 0.880 | 3.875 | 0 | True |
| 100 | 2.062e-04 | 1.292e-04 | 1.983e-04 | 4.042e-04 | 0.626 | 0.962 | 1.960 | 0 | True |
| 1000 | 2.062e-05 | 1.974e-05 | 2.054e-05 | 2.280e-05 | 0.957 | 0.996 | 1.106 | 0 | True |

The median converges fast and the extremes slowly. No weight is zero at any of these beta. My first-order derivation gives relative deviation of about p q_l / (2 beta), so closeness needs beta much larger than p times the spread of q. The limit is not attained at beta = 30 or 100.

Check against Theorem 3.1 of [Ying] (p. 6): if lam >= (2 + 2 sqrt 2)(p + 1)(s1 - s2) then W_ij >= 1 / ((s1 - (p + 1) s2 + lam) p). Its formulation matches this repo's linear term. On this S its condition holds only at beta = 1000.

[now: t2b, from `exp2_limit.csv`]

| beta | Thm 3.1 threshold | beta above threshold | Thm 3.1 lower bound | min w | min w >= bound | largest abs gradient, active edges |
|---|---|---|---|---|---|---|
| 30 | 486.6 | False | 3.053e-04 | 7.811e-06 | False | 8.7e-05 |
| 100 | 486.6 | False | 9.935e-05 | 1.292e-04 | True | 1.4e-04 |
| 1000 | 486.6 | True | 1.027e-05 | 1.974e-05 | True | 8.8e-03 |

At beta = 30 the bound fails, which is allowed because the theorem's condition does not hold there.

## 3. Log-sum MM for Problem 1

At iteration t the solver is Problem 1 with q_l + lam / (w_l^t + eps), warm-started at w^t, starting from beta = 0, stopping at relative change < 1e-4 or 50 iterations. Paper 1's solver is unmodified. The per-edge term is passed by S'_ij = S_ij - c_l / 2.

### 3.0 Monotonicity and solver flags

F is the log-sum objective F(w) = q'w - log gdet L(w) + lam sum log(w_l + eps).

[now: t3_flags, from `exp3a_fits.csv`, `exp3a_solves.csv`, `exp3b_fits.csv`, `exp3b_solves.csv`]

| item | fits | L-BFGS-B solves | solves with success = False | log-sum fits | fits that hit the 50-iteration cap | strict F increases, connected fits | of those above 1e-9 relative | largest F change, connected fits (negative = always fell) | fits with a disconnected iterate | F increases in those fits |
|---|---|---|---|---|---|---|---|---|---|---|
| 3(a) synthetic | 900 | 14616 | 4 | 600 | 71 | 0 (0 fits) | 0 | 0.0e+00 | 128 | 1 |
| 3(b) real S | 30 | 670 | 1 | 20 | 7 | 0 (0 fits) | 0 | -7.2e-08 | 3 | 0 |

**F never increased beyond round-off.** Across all 620 log-sum fits, the only strict increase is 1.8e-12, in one fit with a disconnected iterate (N = 100, seed 3, eps = 0.01, lam = 3) [now: `exp3a_fits.csv`]. 0 increases exceeded 1e-9 relative.

**Caveat on F at disconnection.** `log_gdet` drops eigenvalues below 1e-10, so F changes discontinuously when a graph disconnects. F values are not comparable across that event. 128 of 600 synthetic and 3 of 20 real log-sum fits had a disconnected iterate.

**L-BFGS-B flags.** 5 of 15,286 MM and baseline solves reported success = False [now: t3_flags]. The 4 in 3(a) are all status 2 (line-search failure), at eps = 1e-3 and lam in {1, 3}, in fits with a disconnected iterate [now: `exp3a_solves.csv`]. The 1 in 3(b) is status 1 (2,000-iteration limit), at eps = 1e-3, lam = 1 [now: `exp3b_solves.csv`].

**Optimality of the final subproblem.**

[now: t3_kkt, from `exp3a_fits.csv`, `exp3b_fits.csv`]

| item | fits | count | largest abs gradient on active edges | median of that | fits above 1e-2 | smallest gradient on zero edges |
|---|---|---|---|---|---|---|
| 3(a) | never disconnected, lam <= 0.3 | 450 | 2.0e-05 | 3.6e-06 | 0 | 3.9e-04 |
| 3(a) | never disconnected, lam >= 1 | 22 | 1.4e+11 | 8.0e-04 | 10 | -2.8e+11 |
| 3(a) | disconnected at some iterate | 128 | 5.0e+12 | 3.1e-05 | 26 | -5.0e+12 |
| 3(b) | never disconnected, lam <= 0.3 | 15 | 4.1e-05 | 7.1e-06 | 0 | 5.4e-04 |
| 3(b) | never disconnected, lam >= 1 | 2 | 4.8e-03 | 3.0e-03 | 0 | 8.4e+00 |
| 3(b) | disconnected at some iterate | 3 | 2.3e+01 | 2.0e+00 | 2 | 2.5e+02 |

For lam <= 0.3 with connected iterates the active-edge gradient is at most 4.1e-5, so those are valid subproblem solutions. The very large gradients at lam >= 1 come from numerically singular L(w). **Rows at lam >= 1 should not be read as solutions.**

### 3(a) Synthetic data

p = 40, planted connected Erdos-Renyi graph, edge probability 0.1, weights U[0.5, 2], samples from N(0, L^+), 10 seeds. Mean true edges 79.7. Means over 10 seeds. An edge is w > 0. S is the sample covariance, unlike the real S, which is a correlation matrix, so lam values do not carry over between 3(a) and 3(b).

Best points. The parameter is chosen using the truth (best mean F1), so these are optimistic for every method.

[now: t3a_best, from `exp3a_fits.csv`]

| N | true edges | method | chosen par (oracle, best mean F1) | edges | TPR | FPR | F1 (SE) | disconnected |
|---|---|---|---|---|---|---|---|---|
| 20 | 79.7 | beta = 0 (MLE, MM start) |  | 142.4 | 0.619 | 0.133 | 0.443 (0.015) | 1/10 |
| 20 | 79.7 | l1, best beta > 0 | 0.03 | 151.7 | 0.638 | 0.144 | 0.438 (0.014) | 1/10 |
| 20 | 79.7 | log-sum, eps 0.001, best lam | 0.03 | 73.9 | 0.447 | 0.055 | 0.462 (0.024) | 1/10 |
| 20 | 79.7 | log-sum, eps 0.01, best lam | 0.03 | 74.4 | 0.447 | 0.056 | 0.460 (0.024) | 1/10 |
| 100 | 79.7 | beta = 0 (MLE, MM start) |  | 178.3 | 0.949 | 0.147 | 0.585 (0.005) | 0/10 |
| 100 | 79.7 | l1, best beta > 0 | 0.01 | 183.4 | 0.954 | 0.154 | 0.577 (0.006) | 0/10 |
| 100 | 79.7 | log-sum, eps 0.001, best lam | 0.03 | 74.7 | 0.782 | 0.018 | 0.803 (0.015) | 0/10 |
| 100 | 79.7 | log-sum, eps 0.01, best lam | 0.03 | 75.4 | 0.783 | 0.019 | 0.801 (0.015) | 0/10 |
| 400 | 79.7 | beta = 0 (MLE, MM start) |  | 186.4 | 0.997 | 0.153 | 0.598 (0.008) | 0/10 |
| 400 | 79.7 | l1, best beta > 0 | 0.01 | 193.7 | 0.997 | 0.163 | 0.582 (0.009) | 0/10 |
| 400 | 79.7 | log-sum, eps 0.001, best lam | 0.01 | 79.7 | 0.956 | 0.005 | 0.955 (0.011) | 0/10 |
| 400 | 79.7 | log-sum, eps 0.01, best lam | 0.01 | 80.5 | 0.956 | 0.007 | 0.950 (0.011) | 0/10 |

The beta = 0 estimator is not itself sparse enough: FPR is 0.133 to 0.153 and the edge count is 1.8 to 2.3 times the truth. Adding l1 makes that worse at every N.

Edge count along the grid:

[now: t3a_mono, from `exp3a_fits.csv`]

| N | direction tested | grid steps violating it |
|---|---|---|
| 20 | l1, edges rise with beta | 0 of 90 |
| 20 | log-sum eps 0.001, edges fall with lam | 3 of 90 |
| 20 | log-sum eps 0.01, edges fall with lam | 4 of 90 |
| 100 | l1, edges rise with beta | 0 of 90 |
| 100 | log-sum eps 0.001, edges fall with lam | 4 of 90 |
| 100 | log-sum eps 0.01, edges fall with lam | 5 of 90 |
| 400 | l1, edges rise with beta | 0 of 90 |
| 400 | log-sum eps 0.001, edges fall with lam | 9 of 90 |
| 400 | log-sum eps 0.01, edges fall with lam | 5 of 90 |

All 30 log-sum violations occur at steps ending at lam = 1 or 3 [now: `exp3a_fits.csv`], the region where the fits break down.

Full grids, N = 20:

[now: t3a_l1_20, t3a_ls_20, from `exp3a_fits.csv`]

| beta | edges | TPR | FPR | F1 | disconnected fits | L-BFGS-B failures |
|---|---|---|---|---|---|---|
| 0 | 142.4 | 0.619 | 0.133 | 0.443 | 1/10 | 0 |
| 0.01 | 145.9 | 0.621 | 0.138 | 0.438 | 1/10 | 0 |
| 0.03 | 151.7 | 0.638 | 0.144 | 0.438 | 1/10 | 0 |
| 0.1 | 172.8 | 0.681 | 0.170 | 0.429 | 1/10 | 0 |
| 0.3 | 220.8 | 0.746 | 0.231 | 0.395 | 1/10 | 0 |
| 1 | 343.5 | 0.878 | 0.391 | 0.331 | 1/10 | 0 |
| 3 | 553.9 | 0.982 | 0.679 | 0.247 | 0/10 | 0 |
| 10 | 744.3 | 1.000 | 0.949 | 0.193 | 0/10 | 0 |
| 30 | 778.4 | 1.000 | 0.998 | 0.186 | 0/10 | 0 |
| 100 | 780.0 | 1.000 | 1.000 | 0.185 | 0/10 | 0 |

| lam | edges (eps 0.001) | TPR (eps 0.001) | FPR (eps 0.001) | F1 (eps 0.001) | disc. (eps 0.001) | MM cap (eps 0.001) | edges (eps 0.01) | TPR (eps 0.01) | FPR (eps 0.01) | F1 (eps 0.01) | disc. (eps 0.01) | MM cap (eps 0.01) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 133.8 | 0.603 | 0.123 | 0.449 | 1/10 | 0 | 134.8 | 0.604 | 0.124 | 0.447 | 1/10 | 0 |
| 0.0003 | 127.6 | 0.582 | 0.116 | 0.446 | 1/10 | 0 | 129.0 | 0.586 | 0.118 | 0.446 | 1/10 | 0 |
| 0.001 | 118.4 | 0.564 | 0.105 | 0.453 | 1/10 | 0 | 119.4 | 0.564 | 0.107 | 0.450 | 1/10 | 0 |
| 0.003 | 106.4 | 0.529 | 0.092 | 0.452 | 1/10 | 0 | 107.4 | 0.532 | 0.093 | 0.452 | 1/10 | 0 |
| 0.01 | 89.2 | 0.486 | 0.073 | 0.457 | 1/10 | 0 | 89.8 | 0.486 | 0.073 | 0.455 | 1/10 | 0 |
| 0.03 | 73.9 | 0.447 | 0.055 | 0.462 | 1/10 | 0 | 74.4 | 0.447 | 0.056 | 0.460 | 1/10 | 1 |
| 0.1 | 57.6 | 0.383 | 0.039 | 0.442 | 1/10 | 1 | 57.9 | 0.384 | 0.039 | 0.443 | 1/10 | 3 |
| 0.3 | 44.4 | 0.320 | 0.028 | 0.408 | 4/10 | 0 | 44.7 | 0.322 | 0.028 | 0.409 | 4/10 | 0 |
| 1 | 19.9 | 0.111 | 0.016 | 0.172 | 10/10 | 8 | 78.2 | 0.294 | 0.079 | 0.326 | 4/10 | 8 |
| 3 | 26.5 | 0.068 | 0.030 | 0.090 | 10/10 | 1 | 85.7 | 0.148 | 0.105 | 0.101 | 9/10 | 0 |

Full grids, N = 100:

[now: t3a_l1_100, t3a_ls_100, from `exp3a_fits.csv`]

| beta | edges | TPR | FPR | F1 | disconnected fits | L-BFGS-B failures |
|---|---|---|---|---|---|---|
| 0 | 178.3 | 0.949 | 0.147 | 0.585 | 0/10 | 0 |
| 0.01 | 183.4 | 0.954 | 0.154 | 0.577 | 0/10 | 0 |
| 0.03 | 192.5 | 0.957 | 0.166 | 0.560 | 0/10 | 0 |
| 0.1 | 222.6 | 0.968 | 0.208 | 0.510 | 0/10 | 0 |
| 0.3 | 289.8 | 0.985 | 0.302 | 0.425 | 0/10 | 0 |
| 1 | 475.7 | 0.999 | 0.566 | 0.286 | 0/10 | 0 |
| 3 | 683.7 | 1.000 | 0.863 | 0.208 | 0/10 | 0 |
| 10 | 775.5 | 1.000 | 0.994 | 0.186 | 0/10 | 0 |
| 30 | 780.0 | 1.000 | 1.000 | 0.185 | 0/10 | 0 |
| 100 | 780.0 | 1.000 | 1.000 | 0.185 | 0/10 | 0 |

| lam | edges (eps 0.001) | TPR (eps 0.001) | FPR (eps 0.001) | F1 (eps 0.001) | disc. (eps 0.001) | MM cap (eps 0.001) | edges (eps 0.01) | TPR (eps 0.01) | FPR (eps 0.01) | F1 (eps 0.01) | disc. (eps 0.01) | MM cap (eps 0.01) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 158.3 | 0.932 | 0.120 | 0.623 | 0/10 | 0 | 162.0 | 0.932 | 0.126 | 0.614 | 0/10 | 0 |
| 0.0003 | 148.2 | 0.925 | 0.107 | 0.645 | 0/10 | 0 | 151.2 | 0.926 | 0.111 | 0.638 | 0/10 | 0 |
| 0.001 | 130.5 | 0.906 | 0.084 | 0.686 | 0/10 | 0 | 132.9 | 0.908 | 0.087 | 0.679 | 0/10 | 0 |
| 0.003 | 114.2 | 0.886 | 0.063 | 0.727 | 0/10 | 1 | 115.8 | 0.885 | 0.065 | 0.720 | 0/10 | 0 |
| 0.01 | 92.9 | 0.845 | 0.037 | 0.777 | 0/10 | 1 | 93.7 | 0.847 | 0.038 | 0.776 | 0/10 | 1 |
| 0.03 | 74.7 | 0.782 | 0.018 | 0.803 | 0/10 | 0 | 75.4 | 0.783 | 0.019 | 0.801 | 0/10 | 1 |
| 0.1 | 58.1 | 0.672 | 0.007 | 0.773 | 0/10 | 2 | 58.9 | 0.677 | 0.008 | 0.775 | 0/10 | 3 |
| 0.3 | 45.4 | 0.540 | 0.004 | 0.684 | 5/10 | 2 | 45.3 | 0.540 | 0.004 | 0.685 | 3/10 | 0 |
| 1 | 3.2 | 0.035 | 0.000 | 0.068 | 10/10 | 10 | 106.5 | 0.422 | 0.105 | 0.414 | 2/10 | 5 |
| 3 | 7.9 | 0.061 | 0.004 | 0.101 | 10/10 | 1 | 6.7 | 0.058 | 0.003 | 0.098 | 10/10 | 0 |

Full grids, N = 400:

[now: t3a_l1_400, t3a_ls_400, from `exp3a_fits.csv`]

| beta | edges | TPR | FPR | F1 | disconnected fits | L-BFGS-B failures |
|---|---|---|---|---|---|---|
| 0 | 186.4 | 0.997 | 0.153 | 0.598 | 0/10 | 0 |
| 0.01 | 193.7 | 0.997 | 0.163 | 0.582 | 0/10 | 0 |
| 0.03 | 209.4 | 0.997 | 0.186 | 0.550 | 0/10 | 0 |
| 0.1 | 261.1 | 0.997 | 0.260 | 0.467 | 0/10 | 0 |
| 0.3 | 376.0 | 1.000 | 0.423 | 0.350 | 0/10 | 0 |
| 1 | 587.1 | 1.000 | 0.725 | 0.239 | 0/10 | 0 |
| 3 | 750.5 | 1.000 | 0.958 | 0.192 | 0/10 | 0 |
| 10 | 779.5 | 1.000 | 0.999 | 0.185 | 0/10 | 0 |
| 30 | 780.0 | 1.000 | 1.000 | 0.185 | 0/10 | 0 |
| 100 | 780.0 | 1.000 | 1.000 | 0.185 | 0/10 | 0 |

| lam | edges (eps 0.001) | TPR (eps 0.001) | FPR (eps 0.001) | F1 (eps 0.001) | disc. (eps 0.001) | MM cap (eps 0.001) | edges (eps 0.01) | TPR (eps 0.01) | FPR (eps 0.01) | F1 (eps 0.01) | disc. (eps 0.01) | MM cap (eps 0.01) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 153.8 | 0.994 | 0.107 | 0.680 | 0/10 | 0 | 161.2 | 0.994 | 0.117 | 0.659 | 0/10 | 0 |
| 0.0003 | 137.7 | 0.993 | 0.084 | 0.729 | 0/10 | 0 | 142.5 | 0.993 | 0.091 | 0.713 | 0/10 | 0 |
| 0.001 | 116.2 | 0.986 | 0.054 | 0.803 | 0/10 | 0 | 119.6 | 0.989 | 0.059 | 0.791 | 0/10 | 0 |
| 0.003 | 96.6 | 0.978 | 0.027 | 0.885 | 0/10 | 0 | 98.5 | 0.978 | 0.030 | 0.875 | 0/10 | 0 |
| 0.01 | 79.7 | 0.956 | 0.005 | 0.955 | 0/10 | 0 | 80.5 | 0.956 | 0.007 | 0.950 | 0/10 | 0 |
| 0.03 | 72.1 | 0.900 | 0.001 | 0.942 | 0/10 | 1 | 72.4 | 0.903 | 0.001 | 0.944 | 0/10 | 0 |
| 0.1 | 58.7 | 0.742 | 0.000 | 0.850 | 0/10 | 2 | 59.1 | 0.747 | 0.000 | 0.853 | 0/10 | 2 |
| 0.3 | 47.1 | 0.596 | 0.000 | 0.745 | 0/10 | 0 | 47.2 | 0.597 | 0.000 | 0.746 | 0/10 | 0 |
| 1 | 3.4 | 0.042 | 0.000 | 0.080 | 10/10 | 10 | 73.6 | 0.346 | 0.066 | 0.377 | 4/10 | 7 |
| 3 | 88.5 | 0.195 | 0.104 | 0.180 | 9/10 | 0 | 6.7 | 0.059 | 0.003 | 0.103 | 10/10 | 0 |

**Reading.**
- eps = 1e-3 and 1e-2 give nearly the same results for lam <= 0.3.
- At N = 20 recall falls steadily as the graph is thinned, and F1 is flat. Log-sum gives the right edge count there, but it does not find the right edges.
- **MM can only remove edges in practice.** An edge at exactly zero at the start carries penalty lam / eps, so it almost never enters. TPR is effectively capped by the beta = 0 start.
- Disconnection: at lam = 0.3 it appears in 16 of 60 fits, at lam = 1 in 40 of 60, at lam = 3 in 58 of 60 [now: `exp3a_fits.csv`]. Below lam = 0.3 the only cases are both eps at N = 20, seed 9, whose beta = 0 start is already disconnected.

### 3(b) Real S

p = 97, 753 days, correlation S. Within-sector share is the share of edges joining stocks in the same sector.

[now: t3b_l1, from `exp3b_fits.csv`]

| beta | edges (w > 0) | edges (w > 1e-4) | within-sector share | components | L-BFGS-B failures |
|---|---|---|---|---|---|
| 0 | 920 | 918 | 76.6% | 1 | 0 |
| 0.01 | 928 | 927 | 76.6% | 1 | 0 |
| 0.03 | 944 | 944 | 76.6% | 1 | 0 |
| 0.1 | 988 | 987 | 76.1% | 1 | 0 |
| 0.3 | 1128 | 1124 | 74.4% | 1 | 0 |
| 1 | 1547 | 1542 | 70.5% | 1 | 0 |
| 3 | 2465 | 2451 | 60.6% | 1 | 0 |
| 10 | 4059 | 3972 | 44.7% | 1 | 0 |
| 30 | 4656 | 4641 | 39.5% | 1 | 0 |
| 100 | 4656 | 4656 | 39.5% | 1 | 0 |

[now: t3b_ls, from `exp3b_fits.csv`, `exp3b_solves.csv`]

| eps | lam | edges (w > 0) | edges (w > 1e-4) | within-sector share | components | MM iterations | MM converged | L-BFGS-B failures |
|---|---|---|---|---|---|---|---|---|
| 0.001 | 0.0001 | 737 | 737 | 79.1% | 1 | 17 | True | 0 |
| 0.001 | 0.0003 | 658 | 658 | 80.2% | 1 | 28 | True | 0 |
| 0.001 | 0.001 | 532 | 532 | 81.2% | 1 | 50 | False | 0 |
| 0.001 | 0.003 | 427 | 427 | 82.7% | 1 | 20 | True | 0 |
| 0.001 | 0.01 | 318 | 318 | 84.6% | 1 | 50 | False | 0 |
| 0.001 | 0.03 | 224 | 224 | 86.2% | 1 | 50 | False | 0 |
| 0.001 | 0.1 | 156 | 156 | 89.7% | 1 | 31 | True | 0 |
| 0.001 | 0.3 | 31 | 31 | 100.0% | 66 | 11 | True | 0 |
| 0.001 | 1 | 96 | 96 | 93.8% | 1 | 50 | False | 1 |
| 0.001 | 3 | 1 | 1 | 100.0% | 96 | 12 | True | 0 |
| 0.01 | 0.0001 | 810 | 810 | 77.3% | 1 | 12 | True | 0 |
| 0.01 | 0.0003 | 706 | 706 | 79.2% | 1 | 20 | True | 0 |
| 0.01 | 0.001 | 565 | 565 | 80.4% | 1 | 33 | True | 0 |
| 0.01 | 0.003 | 448 | 448 | 81.9% | 1 | 48 | True | 0 |
| 0.01 | 0.01 | 327 | 327 | 84.4% | 1 | 50 | False | 0 |
| 0.01 | 0.03 | 233 | 233 | 85.4% | 1 | 41 | True | 0 |
| 0.01 | 0.1 | 162 | 162 | 88.9% | 1 | 50 | False | 0 |
| 0.01 | 0.3 | 119 | 119 | 90.8% | 1 | 27 | True | 0 |
| 0.01 | 1 | 107 | 107 | 88.8% | 1 | 50 | False | 0 |
| 0.01 | 3 | 1 | 1 | 100.0% | 96 | 10 | True | 0 |

**Reading.**
- Sparsity is restored in the literal sense: the edge count falls smoothly with lam, from 920 at the start down to about 156 at lam = 0.1 (eps = 1e-3).
- The within-sector share rises from 76.6% at beta = 0 to 89.7% at that point. This is a suggestive consistency check, not validation: the real graph has no ground truth.
- The MM path is not reliable at the high end. eps = 1e-3 gives 66 components at lam = 0.3, then a connected 96-edge graph at lam = 1 with a cap hit and an L-BFGS-B failure. So the path is not monotone.
- Support is limited to the 920 edges of the beta = 0 start.

## 4. Graphical lasso solver check

p = 40, N = 400, seed 0, lambda = 0.025899 (0.2 lmax), both off-diagonal triangles counted.

**Alignment.** Neither solver penalises the diagonal: `sklearn/covariance/_graph_lasso.py:54`, `:103-104` and its docs; `paper2_ticc/solver/toeplitz_admm.py:35-36`, `:59-60`. No adjustment was needed. Numerically, at the solutions, inv(Q) - S is about zero on the diagonal, against 0.026 if the diagonal were penalised:

[now: t4b, from `exp4_diagnostics.json`]

| solver | max abs (inv Q - S) on diagonal | same, if the diagonal were penalised | off-diag KKT, active | off-diag KKT, zero | objective | edges |
|---|---|---|---|---|---|---|
| admm default (tol 1e-4, 1000 iters) | 2.8e-03 | 0.026 | 2.7e-04 | 0.0e+00 | -26.30640092 | 71 |
| admm study setting (tol 1e-6, 50000 iters) | 3.7e-05 | 0.026 | 3.7e-06 | 0.0e+00 | -26.30721147 | 71 |
| admm tight (tol 1e-8, 200000 iters) | 3.9e-07 | 0.026 | 3.8e-08 | 0.0e+00 | -26.30721157 | 71 |
| sklearn default (tol 1e-4, enet 1e-4) | 1.5e-06 | 0.026 | 9.5e-06 | 0.0e+00 | -26.30721156 | 71 |
| sklearn tight (tol 1e-10, enet 1e-10) | 4.3e-12 | 0.026 | 6.8e-12 | 0.0e+00 | -26.30721157 | 71 |

[now: t4, from `exp4_compare.csv`]

| ADMM | sklearn | max abs Q difference | edges in both | ADMM only | sklearn only | Jaccard | sklearn iterations | sklearn convergence warning |
|---|---|---|---|---|---|---|---|---|
| admm default (tol 1e-4, 1000 iters) | sklearn default (tol 1e-4, enet 1e-4) | 3.29e-01 | 71 | 0 | 0 | 1.000 | 4 | False |
| admm default (tol 1e-4, 1000 iters) | sklearn tight (tol 1e-10, enet 1e-10) | 3.29e-01 | 71 | 0 | 0 | 1.000 | 6 | True |
| admm study setting (tol 1e-6, 50000 iters) | sklearn default (tol 1e-4, enet 1e-4) | 4.56e-03 | 71 | 0 | 0 | 1.000 | 4 | False |
| admm study setting (tol 1e-6, 50000 iters) | sklearn tight (tol 1e-10, enet 1e-10) | 4.55e-03 | 71 | 0 | 0 | 1.000 | 6 | True |
| admm tight (tol 1e-8, 200000 iters) | sklearn default (tol 1e-4, enet 1e-4) | 3.03e-04 | 71 | 0 | 0 | 1.000 | 4 | False |
| admm tight (tol 1e-8, 200000 iters) | sklearn tight (tol 1e-10, enet 1e-10) | 4.75e-05 | 71 | 0 | 0 | 1.000 | 6 | True |

**Reading.** Support is identical in every comparison. Max abs Q difference depends heavily on ADMM's tolerance: the shipped default (tol 1e-4, 1,000 iterations) leaves 0.329, so it is not safe for comparing Q values. The tight setting agrees with tight sklearn to 4.75e-5. sklearn raised a convergence warning at tolerance 1e-10, though its KKT residual is 6.8e-12.

## 5. Reweighted graphical lasso

p = 40, signed Erdos-Renyi Q, off-diagonals +/- U[0.5, 2], diagonal = sum of abs(off-diagonals) + 1, 10 seeds. BIC = N (tr(SQ) - log det Q) + log(N) * edges. ADMM tol 1e-6, 50,000 iterations.

[now: t5_truth, from `exp5_truth.csv`]

| mean true edges | lambda_min(Q), range | min scaled abs(q_ij) | mean of median scaled abs(q_ij) | max scaled abs(q_ij) |
|---|---|---|---|---|
| 80.4 | 1.000 to 1.836 | 0.047 | 0.185 | 0.497 |

### At the BIC-chosen lambda (the requested comparison)

[now: t5, from `exp5_grid.csv`]

| N | method | edges | TPR | FPR | F1 (SE) | bias (SE) | BIC at either grid edge | BIC at lowest penalty on grid |
|---|---|---|---|---|---|---|---|---|
| 20 | plain | 0.7 | 0.002 | 0.001 | 0.004 (0.003) | -1.245 (0.012) | 7/10 | 0/10 |
| 20 | reweighted, eps 0.001 | 167.2 | 0.266 | 0.208 | 0.170 (0.011) | 0.140 (0.197) | 9/10 | 9/10 |
| 20 | reweighted, eps 0.01 | 173.6 | 0.284 | 0.215 | 0.178 (0.011) | 0.306 (0.146) | 10/10 | 10/10 |
| 100 | plain | 16.9 | 0.129 | 0.010 | 0.198 (0.041) | -1.191 (0.018) | 1/10 | 0/10 |
| 100 | reweighted, eps 0.001 | 32.8 | 0.215 | 0.022 | 0.299 (0.023) | -0.855 (0.048) | 1/10 | 1/10 |
| 100 | reweighted, eps 0.01 | 32.2 | 0.214 | 0.021 | 0.299 (0.023) | -0.857 (0.048) | 1/10 | 1/10 |
| 400 | plain | 118.8 | 0.797 | 0.078 | 0.641 (0.017) | -0.736 (0.030) | 0/10 | 0/10 |
| 400 | reweighted, eps 0.001 | 73.3 | 0.747 | 0.019 | 0.776 (0.018) | -0.239 (0.032) | 0/10 | 0/10 |
| 400 | reweighted, eps 0.01 | 73.6 | 0.743 | 0.020 | 0.768 (0.018) | -0.245 (0.036) | 0/10 | 0/10 |

Paired against plain, same seed:

[now: t5_paired, from `exp5_grid.csv`]

| N | reweighted vs plain | F1 change (SE) | seeds better / tied / worse | change in abs(bias) (SE), negative = less biased | seeds with smaller abs(bias) |
|---|---|---|---|---|---|
| 20 | reweighted, eps 0.001 | +0.165 (0.011) | 10 / 0 / 0 | -0.734 (0.102) | 10 of 10 |
| 20 | reweighted, eps 0.01 | +0.174 (0.011) | 10 / 0 / 0 | -0.794 (0.089) | 10 of 10 |
| 100 | reweighted, eps 0.001 | +0.101 (0.042) | 7 / 2 / 1 | -0.336 (0.054) | 10 of 10 |
| 100 | reweighted, eps 0.01 | +0.101 (0.041) | 7 / 2 / 1 | -0.333 (0.054) | 10 of 10 |
| 400 | reweighted, eps 0.001 | +0.135 (0.024) | 10 / 0 / 0 | -0.497 (0.012) | 10 of 10 |
| 400 | reweighted, eps 0.01 | +0.127 (0.024) | 10 / 0 / 0 | -0.491 (0.014) | 10 of 10 |

### Flags

[now: t5_flags, from `exp5_grid.csv`, `exp5_solves.csv`]

| grid fits | ADMM solves | fits with a non-converged ADMM solve | fits where the PD guard fired | reweighted fits | MM not converged (50-iteration cap or budget) | stopped by the 500,000 ADMM iteration budget | strict F increases | of those above 1e-9 relative | largest F change |
|---|---|---|---|---|---|---|---|---|---|
| 1080 | 4198 | 0 | 0 | 630 | 1 | 0 | 0 (0 fits) | 0 | -1.0e-09 |

All ADMM solves converged, F never rose, and only one fit hit the MM cap (N = 400, seed 8, eps = 0.01, 0.215 lmax, not BIC-selected) [now: `exp5_grid.csv`].

### Best penalty along the grid (uses the truth, secondary)

[now: t5_oracle, from `exp5_grid.csv`]

| N | method | penalty / lmax (best mean F1, oracle) | edges | TPR | FPR | F1 (SE) | bias (SE) |
|---|---|---|---|---|---|---|---|
| 20 | plain | 0.141 | 237.3 | 0.414 | 0.292 | 0.209 (0.010) | -0.881 (0.023) |
| 20 | reweighted, eps 0.001 | 0.000215 | 183.7 | 0.296 | 0.229 | 0.179 (0.010) | 0.325 (0.155) |
| 20 | reweighted, eps 0.01 | 0.00215 | 173.6 | 0.284 | 0.215 | 0.178 (0.011) | 0.306 (0.146) |
| 100 | plain | 0.247 | 120.3 | 0.496 | 0.115 | 0.395 (0.010) | -0.975 (0.023) |
| 100 | reweighted, eps 0.001 | 0.000215 | 179.4 | 0.577 | 0.190 | 0.360 (0.011) | -0.240 (0.047) |
| 100 | reweighted, eps 0.01 | 0.00215 | 171.9 | 0.574 | 0.180 | 0.369 (0.011) | -0.251 (0.046) |
| 400 | plain | 0.187 | 95.2 | 0.688 | 0.057 | 0.621 (0.016) | -0.834 (0.056) |
| 400 | reweighted, eps 0.001 | 0.0215 | 65.6 | 0.715 | 0.012 | 0.781 (0.020) | -0.282 (0.040) |
| 400 | reweighted, eps 0.01 | 0.0215 | 67.2 | 0.717 | 0.014 | 0.775 (0.019) | -0.280 (0.039) |

### Reading, by N

**N = 400: reweighting helps, cleanly.** F1 rises by 0.135 (eps 1e-3) and 0.127 (eps 1e-2), better in 10 of 10 seeds. Bias moves from -0.736 to -0.239 and -0.245, smaller in 10 of 10 seeds [now: t5, t5_paired]. BIC is interior for all three methods. The oracle view agrees: F1 0.781 and 0.775 against 0.621 [now: t5_oracle].

**N = 100: qualified.** Under BIC, F1 rises by 0.101 (SE about 0.042), with 7 seeds better, 2 tied and 1 worse. abs(bias) falls by about 0.33, in 10 of 10 seeds [now: t5_paired]. But BIC under-selects badly for plain glasso (16.9 edges on average against 80.4 true) [now: t5, t5_truth]. Under the oracle view plain beats reweighted, 0.395 against 0.360 and 0.369, and reweighted's best is at the lowest penalty on its cut grid, so a wider grid might change this [now: t5_oracle].

**N = 20: not determined.** The table shows a large apparent gain, and it should not be cited as one.
- Plain BIC picks the near-empty graph: 0.7 edges on average, at 1.0 lmax in 7 seeds and 0.756 lmax in 3 [now: t5, `exp5_grid.csv`].
- Reweighted BIC picks the lowest grid penalty in 19 of 20 cases, and BIC is still falling there. BIC keeps improving as penalties shrink, since N < p makes the likelihood unbounded, so the choice is set by where the grid was cut [now: t5, `exp5_grid.csv`].
- The bias near zero is cancellation. With TPR 0.266 about 73% of true edges are zero, contributing about -0.92 to the average. To reach +0.140 the detected ones must be overestimated by about 4 on average, against a mean true magnitude of 1.25 (my arithmetic from [now: t5]). SE of the bias is 0.197, larger than the mean.
- Under the oracle view plain beats reweighted, 0.209 against 0.179 and 0.178, again with reweighted at its grid edge [now: t5_oracle].

**Overall.** Log-sum reweighting reduces bias and improves F1 where BIC selects a sensible model. BIC fails for small N and the study cannot separate that from reweighting there.

## 6. Runtime per fit

Single process, single thread, 3 repeats, no other study process running. MM timings exclude the start solution. Real S at p = 97, simulated data at p = 40.

[now: t6, from `exp6_runtime.csv`]

| solver | p | data | median s per fit | range, 3 repeats | inner solves / ADMM iterations | all L-BFGS-B success | converged |
|---|---|---|---|---|---|---|---|
| Problem 1, beta = 0 (start of MM) | 40 | simulated, N = 100 | 0.046 | 0.046 to 0.049 | 1 | True | True |
| Log-sum MM on Problem 1 (lam 0.01, eps 0.01) | 40 | simulated, N = 100 | 0.897 | 0.887 to 0.900 | 25 | True | True |
| ADMM graphical lasso, per-entry weights | 40 | simulated, N = 100 | 0.178 | 0.177 to 0.178 | 925 | n/a | True |
| ADMM graphical lasso, no weights | 40 | simulated, N = 100 | 0.181 | 0.181 to 0.184 | 930 | n/a | True |
| Reweighted glasso MM (lam 0.01 lmax, eps 0.01) | 40 | simulated, N = 100 | 0.709 | 0.705 to 0.713 | 8 | n/a | True |
| sklearn graphical_lasso (reference, defaults) | 40 | simulated, N = 100 | 0.004 | 0.004 to 0.026 | n/a | n/a | n/a |
| Problem 1, beta = 0 (start of MM) | 97 | real S | 0.479 | 0.468 to 0.483 | 1 | True | True |
| Log-sum MM on Problem 1 (lam 0.01, eps 0.01) | 97 | real S | 14.745 | 14.705 to 14.900 | 50 | True | False |
| ADMM graphical lasso, per-entry weights | 97 | real S | 0.219 | 0.218 to 0.219 | 232 | n/a | True |
| ADMM graphical lasso, no weights | 97 | real S | 0.258 | 0.258 to 0.261 | 271 | n/a | True |
| Reweighted glasso MM (lam 0.01 lmax, eps 0.01) | 97 | real S | 2.308 | 2.302 to 2.327 | 27 | n/a | True |
| sklearn graphical_lasso (reference, defaults) | 97 | real S | 0.245 | 0.238 to 0.250 | n/a | n/a | n/a |

Log-sum MM at p = 97 hit the 50-iteration cap, so 14.7 s is the cost of the cap, not of convergence. sklearn is at its default tolerances, which is why it is not directly comparable with the ADMM at tol 1e-6.

## Risks for the 4-page report

1. **The Laplacian learner cannot count as a course estimator** [COURSE]. The main contribution of this pilot sits outside the two required estimators, so it has to be framed as added analysis. Part C2 (reweighted glasso) fits; the Laplacian part needs care with space.
2. **The 97-stock panel needs professor approval for Part B; NIFTY 50 is pre-approved** [COURSE]. The real-data results here use the 97-stock panel.
3. **Every headline Problem 1 number uses lam chosen with the truth.** There is no data-driven lam for the Laplacian estimator here. A claim that log-sum "works" needs a selection rule that does not use the truth.
4. **BIC is unreliable when N <= p and at low penalties.** N = 20 reweighted results are controlled by the grid cut. Plain BIC selects almost nothing at N = 20 and too little at N = 100.
5. **The grid was cut after timing, and only for the reweighted method.** This should be stated if N = 20 or N = 100 results are shown. A faster solver could remove the cut.
6. **MM cannot add edges missing from the beta = 0 start.** Recall is capped, which matters most at N = 20. Comparing starts would be a separate study.
7. **The bias metric hides cancellation.** Missed edges count as under-estimation and retained ones can be over-estimated. A per-edge bias on true positives would be cleaner.
8. **Non-convergence.** 71 of 600 synthetic and 7 of 20 real log-sum fits hit the 50-iteration cap [now: t3_flags]. Rows at lam >= 1 have large gradients or disconnection, and should not be reported as solutions.
9. **No independent check of L-BFGS-B on Problem 1** [scoping]. KKT residuals here are a partial check only.
10. **Item 4 is a single example** at one lambda, N = 400. Agreement at small N or small lambda is untested, and the ADMM default tolerance is not adequate for Q comparisons.
11. **Theorem 3.1 of [Ying] applies only at beta = 1000 on this S.** It should not be cited as explaining the behaviour at usual beta values.
12. **Scale mismatch.** Synthetic S in 3(a) is a covariance and real S a correlation, so lam values should not be transferred. Synthetic edge weights and sample sizes differ from the real panel.
13. **Evidence strength.** 10 seeds per cell. One real panel. No ground truth for real data; within-sector share is not accuracy.
14. **Space and reproducibility.** The limit is 4 pages, code must reproduce every figure and table, and Gen-AI use must be stated [COURSE]. Six items will not fit at this depth. As a suggestion, the report could centre on items 1, 3 and 5 with items 2, 4 and 6 in brief, subject to the professor's view. The pilot is committed on `sc663/pilot2` only, so the submitted code still needs a final home.

## Reproduce

From the repo root, on branch `sc663/pilot2`:

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python sc663/exp1_identity.py
.venv/bin/python sc663/exp2_limit.py
.venv/bin/python sc663/exp4_admm_vs_sklearn.py
.venv/bin/python sc663/exp3a_mm_synthetic.py --workers 6
.venv/bin/python sc663/exp3b_mm_real.py --workers 6
.venv/bin/python sc663/exp5_timing_probe.py | tee sc663/results/exp5_timing_probe.log
.venv/bin/python sc663/exp5_reweighted_glasso.py --workers 6
.venv/bin/python sc663/exp6_runtime.py
.venv/bin/python sc663/build_tables.py
.venv/bin/python sc663/build_report.py
```

Run `exp6_runtime.py` by itself so its timings are clean. Each item 5 dataset took 7 to 52 s on 6 workers [now: console output of that run]. `--resume` on item 5 reuses finished datasets in `sc663/results/exp5_parts/`.

Environment [now]: Python 3.12.0, numpy 2.4.6 (Apple Accelerate), scipy 1.18.0, scikit-learn 1.9.0, pandas 3.0.3.
