# SC663 scoping: Phase 1 audit

Audited 9 November 2026, branch `proposal/part2`, commit `c829324`. Phase 1 changed nothing in the repo except adding this file. Phase 2 (pilot) has not been started.

**Source tags.** `file:line` or a function name means the value is in the repo. **[now]** means measured during this audit. **Not found** means I searched and it is not in the repo.

**Short paths.** `P1/` = `paper1_gmrf_laplacian/`, `MGL/` = `modularity_graph_learning/`, `REPORT` = `reports/2026-10-27_parts1_2_report.tex`, `PAPER` = `docs/2005.09958v4.pdf`, `COURSE` = `~/Downloads/sc663_project_AUT2026.pdf`, `RN-H` to `RN-L` = sections of `MGL/report_numbers.py --part2` output.

**Measurement environments.** `.venv` is Python 3.12.0, numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, pandas 3.0.3 (the repo's pinned set, `requirements-lock.txt`). Anaconda is Python 3.12.4, numpy 1.26.4, scipy 1.13.1, scikit-learn 1.4.2, pandas 2.2.2. Machine: 8 cores. [now] scripts are in this session's scratchpad (`sc663_timing.py`, `sc663_truth.py`, `sc663_extra.py`) and were not added to the repo.

## Findings that affect the study design

1. **Problem 1's l1 path runs backwards.** Raising beta adds edges: 920 at beta = 0, 4,059 at beta = 10, all 4,656 at beta = 30 and above [now, section 4]. A TPR/FPR curve over beta would not behave like a graphical lasso path, and within-sector precision falls as beta rises.
2. **Algorithm 1 has no sparsity parameter.** The `beta` argument is accepted and never used (`P1/solver/algorithm1.py:31`, `:76`). A "lambda grid" has no direct meaning for it.
3. **No graphical lasso, neighbourhood selection or CVXPY reference code exists.** The one related solver is the block-Toeplitz ADMM in the TICC replication (section 5).
4. **The Part II simulation has no sparse ground truth.** It has sector labels only. Its implied precision matrix is block-complete without the market and fully dense with it (section 3).
5. **The L-BFGS-B solver has never been compared with an independent solver** (section 5). KKT residuals measured now are small, which supports optimality but does not meet the course's software check.
6. **"Removes the market for free" is shown only at cluster level.** No edge-level evidence exists. The Sherman-Morrison argument for graphical lasso is not found anywhere in the repo.
7. **COURSE restricts Part C to C1 or C2,** and the existing temporal penalty is not the fused graphical lasso of C1 (section 7).
8. **The 97-stock S&P panel needs the professor's approval for Part B.** NIFTY 50 is pre-approved (COURSE p.1).

## Differences between COURSE and the summary in the request

| Item | COURSE says | Consequence |
|---|---|---|
| Part C | "Do one of": C1 differential networks or C2 log-sum penalty (p.2) | A free-form market-factor extension does not qualify on its own. It would have to be framed inside C1 or C2, or agreed with the professor. |
| Part B data | Sachs, NIFTY 50, Indian air quality, riboflavin, or "another data set, with my approval" (p.1) | S&P 97 requires approval. |
| Part B methods | "Estimate the network with the methods of Part A" (p.2) | Both course estimators need the 50-subsample run. |
| Estimators | At least two of graphical lasso, neighbourhood selection, sparse modified Cholesky (p.1) | The Laplacian learner cannot count as one of the two. |
| Part A target | Support of Q for samples from N(0, Q^-1) (p.1) | With a market factor Q is dense, so the study's truth (support of Omega) differs from the course's target. The required Part A has to stand on its own. |
| Admin | Gen-AI use must be stated; 5 to 10 minute in-person discussion; pair work needs a contribution sentence (p.1) | Not in the summary. |
| Grading | A 12, B 13, C 10, report and discussion 10, total 45 (p.2) | Not in the summary. |

## 1. Definitions

**Problem 1, as coded** (`P1/solver/laplacian_solver.py`, `learn_laplacian`):

```
min over w >= 0:  sum_l (q_l + beta) w_l - log gdet(L(w))
L(w) = K' diag(w) K,   q_l = S_ii + S_jj - 2 S_ij for edge l = (i,j)
```

| Element | Value | Source |
|---|---|---|
| Linear term and l1 | `q_eff = q + beta`, so the penalty is beta times the sum over i<j of \|L_ij\| | `:107-110`, `:128` |
| Equivalent form | l1 is the same as replacing S with S + (beta/2) I, because q_l rises by beta for every edge | derived from `:107-110` |
| Value in Part II | beta = 10, `max_iter` 2000, `tol` 1e-6 | `MGL/part2.py:35`, `:154` |
| Degree term | none (`degree_control=False`) | `:54`, `:131` |
| What PAPER states | Generic h_alpha(L) in Problem (1), no l1 form given (p.1). "We fixed the beta = 10 for both methods" appears only in the Fig. 2 caption (p.4). | PAPER |
| Origin of beta = 10 in Part II | Copied from `exp1`, which runs Problem 1. PAPER's Fig. 1 uses the two-stage method of its ref. [5] instead (p.4). | `P1/exp1_preprocessing.py:35`, `:83`; `MGL/part2.py:35` |

**Algorithm 1, as coded** (`P1/solver/algorithm1.py`):

```
L0 = Problem 1 with beta = 0
repeat:
  V = eigenvectors of the k smallest eigenvalues of L
  L = argmin over w >= 0:  sum_l q_l(S + eta V V') w_l - log gdet(L(w)) + (rho/2) ||K_sq' w - 1||^2
```

| Element | Value | Source |
|---|---|---|
| Spectral penalty | eta = 300, k = 3 | `MGL/part2.py:34`, `:153` |
| Degree rule | Quadratic penalty, rho = 100, not PAPER's hard diag(L) = 1 | `laplacian_solver.py:131-137`; PAPER Problem (10), p.3 |
| l1 term | None. `beta=0.0` is hard-coded in the L-step, so the function's `beta` argument has no effect. | `algorithm1.py:31`, `:76` |
| Stopping | Relative Frobenius change below 1e-4, at most 80 outer iterations in Part II | `algorithm1.py:35`, `:86-90`; `MGL/part2.py:153` |
| Inner solver | At most 1000 L-BFGS-B iterations, tol 1e-6 | `algorithm1.py:36-37` |
| eta | Repo's choice; PAPER does not report it | `P1/CLAUDE.md` D2 |

**Laplacian singularity.** The solver uses the pseudo-determinant directly: the sum of logs of eigenvalues above 1e-10, with the gradient from the pseudo-inverse over the same set (`laplacian_solver.py:112`, `:116-129`). It does not use log det(L + 11'/p). An all-zero spectrum returns a 1e12 sentinel (`:118-119`). The parameterisation enforces L1 = 0, non-positive off-diagonals and PSD by construction (`:19-20`, `:115`). The L-BFGS-B result status is discarded (`:151-166`).

**How S is formed.**

| Element | Value | Source |
|---|---|---|
| Type | Sample correlation, `np.corrcoef` | `MGL/common.py:34`, `MGL/part2.py:94`; `P1/exp2_kcomponent.py:128` |
| Returns | Log returns of auto-adjusted closes | `P1/data/fetch_data.py:31`, `:44` |
| Window, static graphs | Full panel, T = 753, no rolling | `MGL/common.py:27`; [now] |
| Window, time-varying graphs | 30 days, shift 1 day | `P1/exp3_timevarying.py:25`; `P1/solver/algorithm2.py:91-92` |

**sin^2 theta in code.** `sin2theta(b) = 1 - (sum b)^2 / (p ||b||^2)` (`MGL/part2.py:61-63`). It is applied to correlation loadings, not to the betas of x = b f + eps:

| Case | Input to `sin2theta` | Value | Source |
|---|---|---|---|
| Real data | corr(x_i, ^GSPC) | 0.0637 | `MGL/part2.py:50-53`; `MGL/report_numbers.py:234`; RN-H |
| Real data, OLS betas instead | OLS slope on ^GSPC | 0.0999 | [now] |
| Simulation, cross, delta = 0.5 | Population loadings | 0.1158 | `MGL/part2_bound.py:65-67`; RN-K; REPORT:1017 |
| Simulation, same, raw betas | b_i | 0.2000 | [now] |

The study's formula sigma^2 sum W_ij (b_i - b_j)^2 therefore has to state which b it means. On correlation input it is the loading.

## 2. Real data

| Item | Value | Source |
|---|---|---|
| Size | 97 stocks, 753 days, no missing values | [now]; `P1/data/sp500_3sectors.csv` |
| Dates | 2016-01-05 to 2018-12-31 | [now] |
| Sector counts | Industrials 52, Consumer Staples 28, Energy 17 | [now]; RN data header |
| Sector labels | Hand-written lists, "reconstructed from ~2016 S&P 500 index components" | `P1/data/tickers.py:19-20`, `:47-51` |
| Requested tickers | 107 (55 + 32 + 20) | [now]; `tickers.py:22-44` |
| Dropped at fetch | FTV, HES, HLN, HWM, IR, K, LW, MRO, PXD, WBA | [now] |
| Source | Yahoo Finance via yfinance | `P1/data/fetch_data.py:27-33` |
| Filtering | Keep tickers with at least 90% of prices, then drop any day with a missing value | `fetch_data.py:40-44` |
| Index | ^GSPC log returns, same 753 days | `MGL/sp500_index.csv`, `MGL/part2.py:39-42`; [now] |
| Script that wrote the index file | Not found (only the reader exists; the README states the source) | `MGL/README.md:25` |

**Tickers, Industrials (52):** ADP AIZ ALK ALLE AME AOS BA CAT CHRW CMI CSX CTAS DAL DE DOV EFX EMR ETN EXPD FAST FDX FLS GD GE GWW HON IEX ITW JCI LHX LMT LUV MAS MMM NOC PCAR PH PNR ROK ROP RSG RTX SWK TT TXT UAL UNP UPS URI VRSK WM XYL.

**Consumer Staples (28):** ADM BG CAG CHD CL CLX COST CPB EL GIS HRL HSY KMB KO KR MCD MDLZ MKC MO PEP PG PM SJM STZ SYY TAP TSN WMT.

**Energy (17):** APA BKR COP CTRA CVX DVN EOG FANG HAL MPC OKE OXY PSX SLB VLO WMB XOM.

**Could the pipeline pull NIFTY 50 with small changes? Yes for the data, with two substantive additions.** A probe fetched RELIANCE.NS, TCS.NS and ^NSEI for January 2024 (21 rows, three columns) through the same yfinance call pattern [now]. That is a three-symbol check, not an end-to-end run.

| Change needed | Where |
|---|---|
| NIFTY ticker list: **not found** in the repo | new list, as in `tickers.py` |
| NIFTY sector labels: **not found** | new map, as in `tickers.py:47-51` |
| Dates, ticker variable and output file | `fetch_data.py:18`, `:63-71` |
| Hard-coded panel path and label map | `MGL/common.py:32-35` |
| Hard-coded index file and `SPX` column; an index-fetch script also has to be written | `MGL/part2.py:39-42` |
| K = 3 is hard-coded; NIFTY 50 will have more sectors | `MGL/common.py:23` |

Using today's constituents would add survivorship bias, the same issue the root README records for the Silva universe (`README.md:42-45`).

## 3. Part II simulations

**Generating process** (`MGL/part2.py:109-134`, REPORT:959-967).

```
x_t,i = b_i f_t + s_g(i),t + e_t,i
f_t ~ N(0, 1),  s_g,t ~ N(0, 0.6^2),  e_t,i ~ N(0, 1.2^2), all independent
p = 60 (three sectors of 20), T = 753
```

| Design | Betas | Source |
|---|---|---|
| equal | all 1 (delta = 0) | `part2.py:121-122`, `:144` |
| aligned | 1 - delta, 1, 1 + delta by sector | `part2.py:118-119` |
| cross | within each sector, half at 1 + delta and half at 1 - delta | `part2.py:121-122` |

Coarse grid: delta in {0.2, 0.4, 0.6, 0.8}, seeds {0, 1}, inputs S, S-mode, oracle, both learners (`part2.py:111`; `part2_runs.py:28`, `:34-38`). Fine grid: cross only, delta from 0.400 to 0.600 in steps of 0.025, five seeds (`part2_threshold.py:18-19`).

**Ground truth.** There is no edge set and no weighted graph. The generator returns `X, f, beta, sector` only (`part2.py:134`). The data are not drawn from a Laplacian GMRF. Population precision matrices, computed analytically here [now]:

| Matrix (cross, delta = 0.5) | Non-zero off-diagonals | Within-sector | Across-sector | Scaled \|q_ij\| | lambda_min(Q) |
|---|---|---|---|---|---|
| Omega = (Sigma without market)^-1 | 570 of 1770 (32.2%) | 570 of 570 | 0 of 1200 | all 0.0435 | 0.1157 |
| Q = Sigma^-1 (with market) | 1770 of 1770 | 570 of 570 | 1200 of 1200 | within 0.0351 to 0.0621, across 0.0044 to 0.0179 | 0.0122 |

In the cross design, 600 of Q's off-diagonals are positive, which a Laplacian cannot represent [now]. In the aligned and equal designs none are.

**Could edge-level TPR/FPR be computed from what exists?** Only against the derived "within-sector" support, using the cached graphs (`MGL/part2_cache/`, 126 files plus 270 in `threshold/` [now]). That is a block-complete graph with equal weights at 32% density. It is not an Erdos-Renyi or structured sparse network, it has one edge strength, and it uses neither Cordoba generation method. COURSE Part A needs a new generator.

**What sets the switch location.**

| Parameter | Value | Source |
|---|---|---|
| Sector and noise scale | 0.6 and 1.2, market 1.0 | `part2.py:110` |
| Dimensions | p = 60, T = 753 | `part2.py:109` |
| Learner settings | eta 300, rho 100, sparsity 10 | `part2.py:34-35` |
| Switch, Problem 1 | sin^2 theta 0.116 to 0.143 | REPORT:1039-1040; RN-K |
| Switch, Algorithm 1 | sin^2 theta 0.143 to 0.173 | REPORT:1040-1041; RN-K |
| Measured predictor | ratio \|\|dL\|\|_2 / gap: no switch at 1.067, partial at 1.263, real data 0.669 | REPORT:1143-1149; RN-L |

REPORT:1041-1044 states the location depends on sector strength relative to noise. A sweep over those variances, p or T: not found.

## 4. Edge extraction

| Use | Rule | Source |
|---|---|---|
| Adjacency | W = -L off-diagonal, clipped at 0 | `MGL/common.py:39-43` |
| Components, Algorithm 1 | `W > 1e-4` | `MGL/part2.py:162`, `:195`; `P1/exp2_kcomponent.py:139` |
| Clusters, Problem 1 | No edge rule; k-means on bottom k eigenvectors | `MGL/part2.py:165-166` |
| Algorithm 1 fallback when components != 3 | Same k-means | `MGL/part2.py:165-166` |
| Figures | Top 200 edges (`exp1`); drawing threshold 0.05 (`exp2`); `W > 1e-4` (report figures) | `P1/exp1_preprocessing.py:36`; `P1/exp2_kcomponent.py:39`; `MGL/report_figures.py:58` |

L-BFGS-B's box constraint produces **exact zeros**, so no threshold is needed to define a support. Cached graphs on the real S [now]:

| Graph (of 4,656 pairs) | Exact zeros | w > 0 | w > 1e-4 | w > 0.01 | w > 0.05 | Within-sector share of w > 0 |
|---|---|---|---|---|---|---|
| Problem 1, beta = 10 | 597 | 4,059 | 3,972 | 30 | 0 | 44.7% |
| Algorithm 1 | 3,459 | 1,197 | 1,194 | 974 | 302 | 100% |

Base rate of within-sector pairs is 39.5% [now]. Algorithm 1's exact-zero count moves between 1,196 and 1,198 non-zero edges across environments, while the `> 1e-4` count stays at 1,194 [now].

**Problem 1 path on the real S [now]:**

| beta | Edges | Within-sector share | ARI, spectral k-means vs sectors |
|---|---|---|---|
| 0 | 920 | 76.6% | 0.964 |
| 0.5 | 1,260 | 72.9% | 0.934 |
| 1 | 1,547 | 70.5% | 0.900 |
| 2 | 2,068 | 65.2% | 0.900 |
| 5 | 3,102 | 53.4% | 0.900 |
| 10 | 4,059 | 44.7% | 0.900 |
| 30 | 4,656 | 39.5% | 0.900 |
| 100 | 4,656 | 39.5% | 0.900 |

Part II's beta = 10 is therefore a near-complete graph, and beta = 0 scores higher on clustering (0.964 against the 0.900 reported at REPORT:903). The planted-graph solver test shows the same behaviour: a true path on p = 10 (9 edges) is learned with 45 of 45 edges at beta = 0.5 (`P1/tests/test_solver.py:87-101`; [now]). Published work on this effect is not cited in the repo: not found.

## 5. Existing estimators and solver checks

| Search target | Result | Source |
|---|---|---|
| `sklearn.covariance.GraphicalLasso` | Not found | repo-wide search |
| Neighbourhood selection, sklearn `Lasso` | Not found | repo-wide search |
| Sparse modified Cholesky | Not found | repo-wide search |
| CVXPY code | Not found. Only a note that it was rejected | `P1/CLAUDE.md:46` |
| CVXPY installed | No, in either environment; absent from `requirements.txt` | [now] |
| scikit-learn installed | Yes in both (1.9.0 and 1.4.2) | [now] |
| Silva replication | `sklearn.linear_model` is `LogisticRegression` only | `paper3_market_modularity/experiments/exp7_pca.py:72` |
| Cardoso-Palomar replication | Laplacian learners only. True SGL not implemented | `P1/solver/sgl_benchmark.py:1-16` |
| Toeplitz graphical lasso (ADMM) | Exists, self-written | `paper2_ticc/solver/toeplitz_admm.py:78-135` |

**The ADMM solver.** Reading the code, `w = 1` makes the Toeplitz constraint a symmetrisation only and leaves diagonals unpenalised (`:49-61`), so it reduces to ordinary ADMM graphical lasso with penalty lam over all off-diagonal entries. That has not been run at `w = 1`. Its only test uses n = w = 5 and asserts validity plus F1 above 0.7 (`paper2_ticc/tests/test_ticc.py`, `test_admm_valid_and_recovers_support`). It has never been compared with external software: not found.

**Has L-BFGS-B been checked against an independent solver? No: not found.** ADMM was dropped before any implementation (`P1/CLAUDE.md` section 6). What does exist:

| Check | Coverage | Source |
|---|---|---|
| Structural test, p = 10 path | L1 = 0, off-diagonal sign, PSD, rank only; does not compare edges | `P1/tests/test_solver.py:83-102` |
| Temporal term: finite-difference gradient, Frobenius equality, gamma-to-infinity pin | Recorded in notes; no such test in the repo | `P1/ENGINEERING_NOTES.md:114-115`; `P1/dev_log.md:740` (gitignored) |
| KKT residuals, 18 Problem 1 fits | Largest \|gradient\| on active edges 1.4e-4; gradient positive on all zero edges (smallest 7.4e-7) | [now] |

## 6. Runtime

Real S, p = 97, the `part2.learn` settings, one fit each [now].

| Fit | Environment | Time | Solver detail |
|---|---|---|---|
| Problem 1, beta = 10 | `.venv`, 1 thread | **0.19 s** | 53 iterations, 66 evaluations, converged; identical to cache (difference 0.0) |
| Problem 1, N = 376 subsample | `.venv`, 1 thread | 0.19 s | 52 iterations, converged |
| Problem 1, beta = 10 | Anaconda, 1 thread | 0.43 s | Same iterations; differs from cache by 3e-9 |
| Problem 1, beta = 10 | Anaconda, default threads | 3.45 s | First fit of the run; grid fits after it took 0.46 to 2.08 s |
| Algorithm 1 | `.venv`, 1 thread | **78.24 s** | 31 L-solves, 24,831 evaluations, **9 of 31 L-solves did not report convergence**; identical to cache |
| Algorithm 1 | Anaconda, 1 thread | 153.14 s | 28 L-solves, 8 did not report convergence; differs from cache by 3.0e-4 |
| Algorithm 1 | Anaconda, default threads | 238.84 s | 28 L-solves, 7 did not report convergence; differs from cache by 1.9e-4 |
| Problem 1, simulated p = 60 | Anaconda, default threads | 0.13 s | Converged |
| Algorithm 1, simulated p = 60 | Anaconda, default threads | 8.54 s | 6 L-solves, all converged |
| Problem 1, p = 40 stand-in, N in {20, 100, 400}, beta in {0.1, 10} | Anaconda, default threads | 0.05 to 0.10 s (mean 0.072) | All converged |

Non-convergence means L-BFGS-B returned `success=False`; the reason was not logged. The repo never records this flag (section 1). The default-thread runs overlapped other light work of mine, so treat them as upper figures. Single-thread `.venv` is the basis below.

**Cost estimates** (derived, not measured). Problem 1 over a grid is scaled from 2.9 ms per evaluation (0.19 s / 66) and a mean of 86 evaluations over the ten betas measured, giving about 0.25 s per fit.

| Job | Fits | Problem 1 | Algorithm 1 |
|---|---|---|---|
| Real, 50 subsamples x 20-point grid | 1,000 | about 4 min, 1 process | About 21.7 h, 1 process; about 3.6 h on 6 processes. Requires choosing what to sweep, since it has no lambda (section 1). |
| Real, 50 subsamples x one setting | 50 | about 10 s | About 65 min, 1 process; about 11 min on 6 processes |
| Simulation, 20 x 3 x 2 x 20-point grid | 2,400 | about 3 min at p = 40 | 1.3 h to 5.7 h, p = 60 |
| Same with COURSE's 2 Q methods | 4,800 | about 6 min at p = 40 | 2.7 h to 11.4 h, p = 60 |
| Simulation, one setting, 20 x 3 x 2 | 120 | under 15 s | 4 to 17 min, p = 60 |
| Same with 2 Q methods | 240 | under 30 s | 8 to 34 min, p = 60 |

The request's 20 x 3 x 2 omits COURSE's two Q-generation methods per network and the tuning grid, which is why both versions are listed. Algorithm 1 ranges use 2 s (`MGL/part2_threshold.py:6` states 1 to 2 s) and the 8.54 s measured. Algorithm 1 was not timed on a subsample or at p = 40. Graphical lasso and neighbourhood selection have not been timed (Phase 2).

## 7. Paper 1 temporal penalty

**Exact form in code.** For window t, with L_prev fixed (`P1/solver/laplacian_solver.py:139-144`, `P1/solver/algorithm2.py:96-122`):

```
min over w >= 0:  sum_l q_l w_l - log gdet(L(w)) + gamma (2 ||w - w_prev||^2 + ||K_sq' (w - w_prev)||^2)
gamma = delta / n_t,  delta = 100,  n_t = 30
```

The quadratic equals gamma ||L(w) - L(w_prev)||_F^2 exactly (123.396 on both sides on a random p = 9 case [now]). Settings: `P1/exp3_timevarying.py:25`, `:28`; `algorithm2.py:98`. The first window has no penalty (`algorithm2.py:100-101`). The time-varying run uses beta = 0 and no degree penalty (`algorithm2.py:50-52`).

**Is it equivalent to a fused penalty between consecutive graphs? No, not to the l1 fused penalty in COURSE.** It does couple consecutive graphs, as a squared-difference (ridge-type) term.

| Property | Repo | COURSE C1 fused graphical lasso (p.3) |
|---|---|---|
| Difference penalty | Squared Frobenius, so no exact zeros in the difference | l1 on (Q2 - Q1)_ij, which can set differences exactly to 0 |
| Estimation | Sequential: L_prev is frozen, one graph solved per step | Joint over both graphs |
| Matrix class | Laplacian (singular, attractive only) | Positive definite, any signs |
| Sparsity on each graph | None (beta = 0) | lambda1 on each Q_k |
| Number of graphs | 243 windows on 7 stocks (`algorithm2.py:21`) | 2 |

PAPER's Algorithm 2 also re-estimates all graphs up to t at each step (p.4). The code is a greedy single-graph update (`algorithm2.py:8-9`). This difference is described in the docstring but is not in the deviation table of `P1/CLAUDE.md` section 9.

## 8. Status of Part I and II claims

The 25 lemma tests in `MGL/tests/test_lemma.py` cover Part I and the Part III identity only. Part II is covered by the 9 tests in `MGL/tests/test_part2.py`, not by the 25. All 34 pass under Anaconda [now]. "Cases" counts parametrised instances.

**Part I**

| Claim | Status | Proof | Test (cases) |
|---|---|---|---|
| Reflection: B = I - L - 11'/p under unit degree | Proved | REPORT:488-498 | `test_B_is_reflected_L_on_unit_degree` (5) |
| (a) rank(L) = p - k iff eigenvalue 1 of B has multiplicity k - 1 | Proved | REPORT:507-508, 520-524 | `test_a_rank_iff_multiplicity` (4); built graphs with k blocks, so tests the forward direction |
| (b) Fan identity when lambda_k <= 1 | Proved | REPORT:509-515, 526-531 | `test_b_fan_identity_when_lambda_k_le_1` (3) |
| (b) exact correction max{0, lambda_k - 1} | Proved | REPORT:513, 526-531 | No general test. Only `test_b_fails_on_unit_degree_complete_graph` (1) and `test_b_on_six_cycle_holds_until_lambda_k_exceeds_1` (1), which check specific values |
| (c) mu_1 = max{0, 1 - lambda_2}, unit degree only | Proved | REPORT:516, 533 | `test_c_lambda_max_B` (5) |
| Regular graphs | Proved | REPORT:596-598 | `test_c_regular_graph_reflects_about_c` (3) |
| Normalised pair, any degrees | Proved | REPORT:600-603 | `test_normalised_case_contains_unit_degree_case` (1), `test_unequal_degrees_break_shared_eigenvectors` (1) |
| Plain pair disagrees under unequal degrees | Counterexample | REPORT:605-607 | `test_unequal_degrees_break_shared_eigenvectors` (same test) |
| Part III identity for -tr(V'BV) | Stated with derivation | `reports/2026-10-18_proposal_issues.tex:214-215` | `test_modularity_prior_identity_heterogeneous_degrees` (1) |
| Learned graph matches the identities approximately (degrees 1.0012 to 1.0069, top eigenvalues 1.0052 and 1.0041, ARI 1.000) | Empirical only | REPORT:633-636, 1220-1224 | None; `report_numbers.py` section D |
| rho sweep: algebra degrades, partition holds | Empirical only | REPORT:687 onward | None; section G |

**Part II**

| Claim | Status | Proof | Test (cases) |
|---|---|---|---|
| tr(LS) = tr(LJSJ) | Proved | REPORT:805-815 | `test_laplacian_only_sees_JSJ` (3); learned graphs agree to 2.7e-10 and 1.3e-4 (RN-I) |
| Market term = sigma^2 sum W_ij (b_i - b_j)^2 | Proved | REPORT:821-823 | `test_market_term_is_beta_smoothness` (3) |
| Total penalty = p \|\|b\|\|^2 sin^2 theta | Proved | REPORT:834-844 | Same test |
| Equal betas leave nothing | Proved | REPORT:826-827 | `test_equal_betas_leave_nothing_behind` (1) |
| Step 1 bound on edge weights | Proved, Problem 1 only | REPORT:1076-1106 | No unit test; evaluated in `MGL/part2_bound.py`, factor 1.65 to 4.84 (REPORT:1174-1175) |
| Step 2 Davis-Kahan | Cited theorem, vacuous here (10.9 to 243.5 against ceiling 1.732) | REPORT:1111-1120, 1183 | None |
| Built-in null suffices on S&P (Alg 1 ARI 1.000) | Empirical only | REPORT:1228 | None; RN-I |
| Explicit nulls do not improve on it (0.830 to 0.896; Problem 1 0.802 to 0.900) | Empirical only | REPORT:1229 | None; RN-I |
| Aligned betas harmless | Empirical, simulation | REPORT:980-982 | None; RN-J |
| Cross betas switch clusters to beta | Empirical, simulation | REPORT:1231 | None; RN-J, RN-K |
| Explicit nulls fix it | Empirical, simulation | REPORT:1232 | None; RN-K |
| Switch near \|\|dL\|\|_2 / gap of 1 | Observed, not proved, one design | REPORT:1184-1193, 1235 | None; RN-L |
| Generator and explicit-null construction | Code checks | not applicable | `test_synthetic_beta_patterns` (1), `test_explicit_nulls_are_correlation_matrices` (1) |
| Graphical lasso needs explicit market removal | Not found in repo | not applicable | None |

## 9. Reusable assets

All figures come from `MGL/report_figures.py`, drawn from committed caches into `reports/figures/parts1_2/`. None show TPR/FPR, selection frequencies or F1, so they cannot fill COURSE Parts A or B directly.

| Asset | Source | Use in a 4-page report | Caveat |
|---|---|---|---|
| `fig12_market_real.pdf` | REPORT:881 | S vs JSJ and loadings by sector: motivates the mechanism | S&P data |
| `fig13_real_graphs.pdf` | REPORT:921 | Algorithm 1 under four inputs | S&P data, multi-panel, large |
| `fig14_synthetic_design.pdf` | REPORT:972 | Aligned vs cross design | Tied to the Part II generator |
| `fig16_threshold.pdf` | REPORT:1033 | ARI vs sin^2 theta, the switch | Cluster-level only |
| `fig17_bound.pdf` | REPORT:1164 | \|\|dL\|\|_2 / gap locating the switch | Problem 1 only |
| `fig15_synthetic_graphs.pdf` | REPORT:993 | Graphs before and after the switch | Optional if space allows |
| Table `tab:real` | REPORT:895-915 | Inputs by learner | S&P data |
| Table `tab:threshold` | REPORT:1005-1028 | Switch location | Design-specific |
| Table `tab:bound` | REPORT:1132-1159 | Bound vs measured | Likely too wide for 4 pages |
| `report_numbers.py --part2` | Sections H to L | Regenerates all Part II numbers in seconds | Run under `.venv` (below) |
| `MGL/part2_cache/` | 13 MB, committed | Cluster results need no recomputation | Learned graphs only, no truth |
| `P1/solver/laplacian_solver.py` | Section 1 | The self-implemented Laplacian solver | Not checked against software |

**Reproducibility caveat.** The report's "ARI beta" column (for example 0.277 and 0.295, REPORT:903) reproduces under `.venv`. Under Anaconda the same script prints 0.270 and 0.289 [now]. Only that column changes; ARI against sectors, components and degree ranges are identical. It comes from `pd.qcut` terciles (`MGL/part2.py:175`), and the two environments have different pandas versions; I did not isolate the cause further. Algorithm 1 matched the cache exactly under single-threaded `.venv` and did not under Anaconda; `.venv` with default threads was not tested. COURSE requires code that reproduces every figure and table, so the course code should pin `.venv` and single-threading.
