# SC663 pilot 2: does l1 sparsify the Laplacian-constrained learner, and does log-sum reweighting fix it?

Branch `sc663/pilot2`, created from `proposal/part2` (f53b033). All new code is in `sc663/`. No file that existed before this pilot was changed. The work is committed on this branch only, and is not merged or pushed. Date of runs: 2026-11-10.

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

{{t1}}

**Consequence.** l1 only shifts S by a multiple of the identity. It adds the same amount to every edge's linear term, so it cannot act as a per-edge sparsity device.

## 2. Large-beta limit

[now: t2, from `exp2_limit.csv`]

{{t2}}

The median converges fast and the extremes slowly. No weight is zero at any of these beta. My first-order derivation gives relative deviation of about p q_l / (2 beta), so closeness needs beta much larger than p times the spread of q. The limit is not attained at beta = 30 or 100.

Check against Theorem 3.1 of [Ying] (p. 6): if lam >= (2 + 2 sqrt 2)(p + 1)(s1 - s2) then W_ij >= 1 / ((s1 - (p + 1) s2 + lam) p). Its formulation matches this repo's linear term. On this S its condition holds only at beta = 1000.

[now: t2b, from `exp2_limit.csv`]

{{t2b}}

At beta = 30 the bound fails, which is allowed because the theorem's condition does not hold there.

## 3. Log-sum MM for Problem 1

At iteration t the solver is Problem 1 with q_l + lam / (w_l^t + eps), warm-started at w^t, starting from beta = 0, stopping at relative change < 1e-4 or 50 iterations. Paper 1's solver is unmodified. The per-edge term is passed by S'_ij = S_ij - c_l / 2.

### 3.0 Monotonicity and solver flags

F is the log-sum objective F(w) = q'w - log gdet L(w) + lam sum log(w_l + eps).

[now: t3_flags, from `exp3a_fits.csv`, `exp3a_solves.csv`, `exp3b_fits.csv`, `exp3b_solves.csv`]

{{t3_flags}}

**F never increased beyond round-off.** Across all 620 log-sum fits, the only strict increase is 1.8e-12, in one fit with a disconnected iterate (N = 100, seed 3, eps = 0.01, lam = 3) [now: `exp3a_fits.csv`]. 0 increases exceeded 1e-9 relative.

**Caveat on F at disconnection.** `log_gdet` drops eigenvalues below 1e-10, so F changes discontinuously when a graph disconnects. F values are not comparable across that event. 128 of 600 synthetic and 3 of 20 real log-sum fits had a disconnected iterate.

**L-BFGS-B flags.** 5 of 15,286 MM and baseline solves reported success = False [now: t3_flags]. The 4 in 3(a) are all status 2 (line-search failure), at eps = 1e-3 and lam in {1, 3}, in fits with a disconnected iterate [now: `exp3a_solves.csv`]. The 1 in 3(b) is status 1 (2,000-iteration limit), at eps = 1e-3, lam = 1 [now: `exp3b_solves.csv`].

**Optimality of the final subproblem.**

[now: t3_kkt, from `exp3a_fits.csv`, `exp3b_fits.csv`]

{{t3_kkt}}

For lam <= 0.3 with connected iterates the active-edge gradient is at most 4.1e-5, so those are valid subproblem solutions. The very large gradients at lam >= 1 come from numerically singular L(w). **Rows at lam >= 1 should not be read as solutions.**

### 3(a) Synthetic data

p = 40, planted connected Erdos-Renyi graph, edge probability 0.1, weights U[0.5, 2], samples from N(0, L^+), 10 seeds. Mean true edges 79.7. Means over 10 seeds. An edge is w > 0. S is the sample covariance, unlike the real S, which is a correlation matrix, so lam values do not carry over between 3(a) and 3(b).

Best points. The parameter is chosen using the truth (best mean F1), so these are optimistic for every method.

[now: t3a_best, from `exp3a_fits.csv`]

{{t3a_best}}

The beta = 0 estimator is not itself sparse enough: FPR is 0.133 to 0.153 and the edge count is 1.8 to 2.3 times the truth. Adding l1 makes that worse at every N.

Edge count along the grid:

[now: t3a_mono, from `exp3a_fits.csv`]

{{t3a_mono}}

All 30 log-sum violations occur at steps ending at lam = 1 or 3 [now: `exp3a_fits.csv`], the region where the fits break down.

Full grids, N = 20:

[now: t3a_l1_20, t3a_ls_20, from `exp3a_fits.csv`]

{{t3a_l1_20}}

{{t3a_ls_20}}

Full grids, N = 100:

[now: t3a_l1_100, t3a_ls_100, from `exp3a_fits.csv`]

{{t3a_l1_100}}

{{t3a_ls_100}}

Full grids, N = 400:

[now: t3a_l1_400, t3a_ls_400, from `exp3a_fits.csv`]

{{t3a_l1_400}}

{{t3a_ls_400}}

**Reading.**
- eps = 1e-3 and 1e-2 give nearly the same results for lam <= 0.3.
- At N = 20 recall falls steadily as the graph is thinned, and F1 is flat. Log-sum gives the right edge count there, but it does not find the right edges.
- **MM can only remove edges in practice.** An edge at exactly zero at the start carries penalty lam / eps, so it almost never enters. TPR is effectively capped by the beta = 0 start.
- Disconnection: at lam = 0.3 it appears in 16 of 60 fits, at lam = 1 in 40 of 60, at lam = 3 in 58 of 60 [now: `exp3a_fits.csv`]. Below lam = 0.3 the only cases are both eps at N = 20, seed 9, whose beta = 0 start is already disconnected.

### 3(b) Real S

p = 97, 753 days, correlation S. Within-sector share is the share of edges joining stocks in the same sector.

[now: t3b_l1, from `exp3b_fits.csv`]

{{t3b_l1}}

[now: t3b_ls, from `exp3b_fits.csv`, `exp3b_solves.csv`]

{{t3b_ls}}

**Reading.**
- Sparsity is restored in the literal sense: the edge count falls smoothly with lam, from 920 at the start down to about 156 at lam = 0.1 (eps = 1e-3).
- The within-sector share rises from 76.6% at beta = 0 to 89.7% at that point. This is a suggestive consistency check, not validation: the real graph has no ground truth.
- The MM path is not reliable at the high end. eps = 1e-3 gives 66 components at lam = 0.3, then a connected 96-edge graph at lam = 1 with a cap hit and an L-BFGS-B failure. So the path is not monotone.
- Support is limited to the 920 edges of the beta = 0 start.

## 4. Graphical lasso solver check

p = 40, N = 400, seed 0, lambda = 0.025899 (0.2 lmax), both off-diagonal triangles counted.

**Alignment.** Neither solver penalises the diagonal: `sklearn/covariance/_graph_lasso.py:54`, `:103-104` and its docs; `paper2_ticc/solver/toeplitz_admm.py:35-36`, `:59-60`. No adjustment was needed. Numerically, at the solutions, inv(Q) - S is about zero on the diagonal, against 0.026 if the diagonal were penalised:

[now: t4b, from `exp4_diagnostics.json`]

{{t4b}}

[now: t4, from `exp4_compare.csv`]

{{t4}}

**Reading.** Support is identical in every comparison. Max abs Q difference depends heavily on ADMM's tolerance: the shipped default (tol 1e-4, 1,000 iterations) leaves 0.329, so it is not safe for comparing Q values. The tight setting agrees with tight sklearn to 4.75e-5. sklearn raised a convergence warning at tolerance 1e-10, though its KKT residual is 6.8e-12.

## 5. Reweighted graphical lasso

p = 40, signed Erdos-Renyi Q, off-diagonals +/- U[0.5, 2], diagonal = sum of abs(off-diagonals) + 1, 10 seeds. BIC = N (tr(SQ) - log det Q) + log(N) * edges. ADMM tol 1e-6, 50,000 iterations.

[now: t5_truth, from `exp5_truth.csv`]

{{t5_truth}}

### At the BIC-chosen lambda (the requested comparison)

[now: t5, from `exp5_grid.csv`]

{{t5}}

Paired against plain, same seed:

[now: t5_paired, from `exp5_grid.csv`]

{{t5_paired}}

### Flags

[now: t5_flags, from `exp5_grid.csv`, `exp5_solves.csv`]

{{t5_flags}}

All ADMM solves converged, F never rose, and only one fit hit the MM cap (N = 400, seed 8, eps = 0.01, 0.215 lmax, not BIC-selected) [now: `exp5_grid.csv`].

### Best penalty along the grid (uses the truth, secondary)

[now: t5_oracle, from `exp5_grid.csv`]

{{t5_oracle}}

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

{{t6}}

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
