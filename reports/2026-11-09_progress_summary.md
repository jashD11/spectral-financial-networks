# Progress summary (as of 9 November 2026)

The project replicated three papers, moved to Laplacian versus modularity spectra, and has now finished Parts I and II of Prof. Anguluri's proposal. Part III is waiting on a choice of repair for its objective.

## July to August 2026: replications

- **Paper 1 (Cardoso and Palomar, GMRF Laplacian learning).** The time-varying graphs and crash avoidance replicate, and a temporal-penalty sign bug was fixed along the way. The P&L ranking does not replicate: S2 = −0.011 against S1 = +0.078.
- **Paper 2 (TICC).** Partial replication, with single-seed tables and some checks not implemented.
- **Paper 3 (Silva et al., market modularity).** Four of the 32 paper cells do not reproduce, and an audit traced this to our networks fragmenting on 63% of days.

## August to September 2026: Laplacian versus modularity spectra

The professor asked whether the modularity matrix B carries more than the Fiedler value λ₂(L).

- **Silva network sequence.** B's spectrum detects crises far better than the modularity scalar Q (AUC 0.760 for μ_N(B) against 0.538 for Q).
- **FAAMUNG follow-up, largely negative.** The normalised B is the normalised Laplacian in disguise (proved), and the candidate proxy d̄ − μ₁(B) was retracted as spurious.
- **What survived.** The only thing B can add is how it uses degrees, as a rewiring null. One crash cannot certify any detector: COVID sits at only the 76th percentile for λ₂ (p = 0.243).

Write-up: `reports/2026-09-08_modularity_equivalence.tex`.

## September to mid-October 2026: cleanup and proposal check

The repo was made public-ready in late September. The proposal, *Modularity Matrix Approach for Graph Learning?*, arrived on 16 October, and checking it against the repo turned up the following (`reports/2026-10-18_proposal_issues.tex`):

- **Fig 2 had never really worked.** Three components came back, but ARI against sectors was 0.012, because Algorithm 1 started from a uniform graph where round-off chose the split. Using the paper's 753-day window and starting from the Problem 1 estimate gives 52/28/17 stocks and ARI 1.000.
- **Baseline mislabelled.** `sgl_benchmark.py` is Problem 1 plus l1, not SGL, and is now labelled as such.
- **Part I(c) only applies to unit-degree graphs.** The trading graphs have mean degree 2.13 and degree CV 0.305.
- **Part III is unbounded as written.** The objective is bounded for η < 0.186 and unbounded for η > 0.64 on our data. One suggested repair is the total-degree constraint 1ᵀd = p.

## 27 October 2026: Part I (modularity under the unit-degree rule)

**Result: under the unit-degree rule, modularity adds nothing new.**

With diag(L) = 1, B = I − L − 11ᵀ/p, so each eigenvalue λ of L becomes 1 − λ of B with the same eigenvector (except the all-ones direction, which stays at 0).

- **Claims proved.**
  - (a) L has k components exactly when B has eigenvalue 1 with multiplicity k − 1.
  - (b) The Fan term equals relaxed modularity when λ_k ≤ 1. In general the two sides differ by exactly max{0, λ_k − 1}, shown with two counterexamples.
  - (c) μ₁(B) = max{0, 1 − λ₂}, for unit degree only.
- **When L and B agree.** They agree for regular graphs and for the degree-normalised pair with any degrees. The plain matrices disagree when degrees are unequal.
- **Check on the repaired Fig 2 graph.** Degrees are 1.0012 to 1.0069, because the rule is a penalty (ρ = 100). B's top eigenvalues are 1.0052 and 1.0041, claim (b) misses by 0.0093, and k-means on B recovers the sectors (ARI 1.000).
- **Loosening the rule (ρ from 100 to 0.3).** The algebra breaks: the residual grows from 1.7% to 110% and μ₁(B) reaches 1.65. The three components are still found exactly, and normalised B keeps eigenvalue 1 exactly twice at every ρ. At ρ = 1, three Industrials stocks (EFX, RSG, WM) move into Consumer Staples.

## 27 October 2026: Part II (the market as a built-in null model)

**Result: the Laplacian learner removes the market for free when betas are equal. Unequal betas only cause trouble when they cut across sectors.**

**Mechanism.** Since L1 = 0, tr(LS) = tr(LJSJ), so the learner only ever sees de-averaged returns. Learning from S and from JSJ gives the same graph, to 2.7e-10 for Problem 1 and 1.3e-4 for Algorithm 1. Unequal betas leave a penalty on linking stocks with different betas, σ²·Σ W_ij (b_i − b_j)², whose size is measured by sin²θ.

**Real data (97 S&P stocks, sin²θ = 0.064).** Every explicit market removal does worse than or ties the built-in null. Betas here largely follow sectors (mean regression betas 0.568 Consumer Staples, 1.042 Industrials, 1.192 Energy; 57.7% of loading variance is between sectors), so the leftover penalty helps separate them.

| Input | ARI, Algorithm 1 | ARI, Problem 1 |
|---|---|---|
| S (built-in null), same for JSJ | **1.000** | 0.900 |
| Residual, equal-weight average | 0.896 | 0.867 |
| RMT group part | 0.875 | 0.900 |
| Top eigenvector removed (S-mode) | 0.830 | 0.867 |
| Residual, S&P 500 index | 0.830 | 0.802 |

Algorithm 1 did not reach three components on S-mode, resid-SPX or RMT, so clusters there come from k-means on the bottom three eigenvectors.

**Simulated markets.** When betas follow sectors, clustering never breaks (ARI 1.000 in every run). When half of each sector is high-beta and half low-beta, clusters switch abruptly from sectors to beta groups:

| Learner | Switch range in sin²θ |
|---|---|
| Problem 1 | 0.116 to 0.143 |
| Algorithm 1 | 0.143 to 0.173 |

Explicit market removal recovers the sectors in every one of these runs. The switch location depends on our choice of simulation variances.

**Perturbation bound (Problem 1 only).**

- Step 1, the movement in edge weights, is proved and within a factor of 1.65 to 4.84 of the measured movement.
- Step 2, Davis-Kahan, is proved but vacuous: it gives 10.9 to 243.5 against a ceiling of 1.732, because the eigengap is only about 0.04.
- What the measurements show instead, not proved: the switch comes when ‖ΔL‖₂/gap reaches about 1. There is no switch at 1.067 and a partial one at 1.263. The real data sits at 0.669.

**Runs and deliverables.** 120 main runs plus 270 threshold runs took about 45 minutes. The report to send is `reports/parts1_2_report.pdf` (28 pages, 16 figures, source `reports/2026-10-27_parts1_2_report.tex`). Numbers come from `modularity_graph_learning/report_numbers.py` (`--part1` or `--part2`), and there are 25 lemma tests.

## Current state and possible next steps

Branch `proposal/part2` is pushed (latest commit f53b033) and not merged to main. Which direction to take is the professor's call. Two seem worthwhile:

- **Part III,** once a repair of its objective is chosen. It would also need a Python port of SGL. Any gain would probably have to come from letting degrees differ.
- **Part II on harder data.** A universe where betas vary within sectors could test whether the simulated switch happens in practice, using ‖ΔL‖₂/gap as the diagnostic.
