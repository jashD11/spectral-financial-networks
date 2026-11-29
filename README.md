# Spectral Graph Learning for Financial Networks

SURP 2026 (Summer Undergraduate Research Programme, IIT Bombay) under Prof. Rajasekhar Anguluri, continued as research. Jash Dalal.

## What this is

Three published methods for learning networks of stocks, rebuilt from scratch and tested
against fair baselines. Then original work comparing the two operators behind their crisis
signals: the graph Laplacian and the modularity matrix. Where a paper's indicator loses to a
simple baseline, that is reported as a finding, not left out.

**Terms used below.**
*Graph Laplacian* `L = D − W`: degrees on the diagonal minus the edge weights. Its
second-smallest eigenvalue `λ₂`, the *Fiedler value*, measures how tightly the network holds
together.
*Modularity matrix* `B`: each edge weight minus the weight expected from the two stocks'
degrees alone. *Modularity* `Q` scores how well a split into communities fits the network, and
*Louvain* is the standard algorithm for finding the split.
*Null model*: random networks that keep one property of the real ones (here, each stock's
degree) and scramble the rest.
*AUC*: the chance that a crisis day scores higher than a calm day. 0.5 is a coin flip, 1.0 is
perfect.

## Papers rebuilt

Status labels are the repo's own: *reproduced / partial / not reproduced / not implemented*.
Each folder's `CLAUDE.md` is its status file and records every deviation.

| Paper | What was built | Status | Where |
|---|---|---|---|
| Cardoso & Palomar (2020), *Learning Undirected Graphs in Financial Markets*. Laplacian-constrained GMRF graph learning (GMRF: a Gaussian model whose network is read off the inverse covariance). | Laplacian solver by L-BFGS-B over non-negative edge weights. It is **not** ADMM: the first commit message says ADMM, which was corrected in `27922a8`. Also Algorithm 1 (k-component graphs), Algorithm 2 (graphs that change over time) and the `λ₂` crash-avoidance trading rule. Data: 97 stocks from three S&P 500 sectors over 753 days (2016 to 2018), and 7 stocks over 2019 to 2020. | Fig 1 reproduced, narrowly. Fig 2 reproduced after the 18 Oct 2026 repair (the three sectors recovered exactly). Fig 3 reproduced. Fig 4 **partial**: the rule sits out the crash, but the paper's final ranking does not reproduce. | [`paper1_gmrf_laplacian/`](paper1_gmrf_laplacian/), status in [`CLAUDE.md`](paper1_gmrf_laplacian/CLAUDE.md) §7 |
| Hallac et al. (2017), *Toeplitz Inverse Covariance-Based Clustering* (TICC). | Block-Toeplitz graphical lasso solved by ADMM, plus a dynamic-programming step that assigns time segments to clusters, inside an EM loop. **Synthetic data only**: the paper's case-study data (automobile sensors) is proprietary. | Table 1 TICC F1 reproduced. Table 2 **partial**. Fig 3 reproduced for TICC. Fig 4 **partial**. The `β = 0` ablation **not reproduced**. Window-size robustness, micro-F1 and BIC selection of K **not implemented**. | [`paper2_ticc/`](paper2_ticc/), status in [`CLAUDE.md`](paper2_ticc/CLAUDE.md) §5 and §7 |
| Silva et al. (2015), *Modular Dynamics of Financial Market Networks*. | 360 NYSE stocks, Jan 1986 to Feb 2011, 6,315 daily correlation networks. Louvain communities, the paper's community null model and a degree-preserving one, eight network measures, and a [34-item audit](paper3_market_modularity/PITFALLS.md) of the paper's method. **The universe is survivors only** (see Limitations). | Fixed-density construction, crisis fragmentation, the community null and the ≈0.10 degree-null floor reproduced. Fig 6 / Table S3: 4 of 32 cells **not reproduced**. | [`paper3_market_modularity/`](paper3_market_modularity/), status in [`CLAUDE.md`](paper3_market_modularity/CLAUDE.md) §8 |

Sources: [`phase1_returns.json`](paper3_market_modularity/results/phase1_returns.json) (360
stocks), [`phase0_universe.json`](paper3_market_modularity/results/phase0_universe.json)
(1986-01-02 to 2011-02-28), [`phase2_networks.json`](paper3_market_modularity/results/phase2_networks.json)
(6,315 networks), [`phase6_scoring.json`](paper3_market_modularity/results/phase6_scoring.json)
(4 of 32 cells).

## Key findings

1. **Louvain modularity detects crises at AUC 0.538, barely above a coin flip.** The daily
   correlation threshold the paper computes and then discards reaches **AUC 0.807** on the same
   days, against the same 17 pre-registered crisis windows.
   Source: [`phase8_extensions.json`](paper3_market_modularity/results/phase8_extensions.json)
   (`detectors.modularity.sharp.auc`, `detectors.tau.sharp.auc`).
2. **Random data with no communities reproduces 80% of the market's excess modularity over a
   degree-based null model.** The random data is i.i.d. Gaussian returns passed through the
   identical pipeline. So the level of `Q` says little about real market structure.
   Source: [`phase4_nulls.json`](paper3_market_modularity/results/phase4_nulls.json)
   (`noise_excess.frac_of_real_excess_explained = 0.8009`).
3. **Paper 1's crash-avoidance trading rule trailed buy-and-hold over the paper's window, before
   costs.** To 1 May 2020 the rule ends at a cumulative log-return of −0.0111 against +0.0779 for
   buy-and-hold, invested on 79 of 201 days. It does sit out the COVID crash, but it re-enters
   too late for the rebound.
   Source: output of [`exp4_trading.py`](paper1_gmrf_laplacian/exp4_trading.py), recorded in
   [`ENGINEERING_NOTES.md`](paper1_gmrf_laplacian/ENGINEERING_NOTES.md) §5.
4. **The two operators are one operator.** The degree-normalised modularity matrix equals `I`
   minus the normalised Laplacian minus a rank-one term, `B_n = I − L_sym − uuᵀ`. So the two
   share eigenvectors, and their eigenvalues pair as `μ = 1 − λ`. This is proved algebraically
   and checked numerically to about 1.8e-15 across all 243 windows of Paper 1's time-varying
   graphs. No indicator built from the normalised `B` can carry information the Laplacian lacks.
   Source: [`modularity_indicator/FINDINGS.md`](modularity_indicator/FINDINGS.md),
   [`reports/2026-09-08_modularity_equivalence.tex`](reports/2026-09-08_modularity_equivalence.tex);
   re-derived by `modularity_indicator/report_numbers.py`.
5. **Prof. Anguluri's proposal, Parts I and II.** The proposal is Prof. Anguluri's. The work on it
   covers when the Laplacian and modularity matrix agree under a unit-degree rule, with proofs and
   counterexamples; whether the learner removes the market factor on its own, on real data and in
   a synthetic market simulation; and a two-step perturbation bound checked against the
   measurements. It is written up as a 28-page report.
   Source: [`reports/parts1_2_report.pdf`](reports/parts1_2_report.pdf)
   (from [`2026-10-27_parts1_2_report.tex`](reports/2026-10-27_parts1_2_report.tex)).

Also documented: a dead Fiedler signal in this repo's first Paper 1 pipeline, traced to an
inverted temporal-penalty sign and fixed ([`ENGINEERING_NOTES.md`](paper1_gmrf_laplacian/ENGINEERING_NOTES.md)
§4). Also, Silva et al. compute every correlation on 30-day windows slid by one day, so the
paper's 6,315 points carry 211 non-overlapping ones
([`phase6_scoring.json`](paper3_market_modularity/results/phase6_scoring.json), `n_nonoverlapping`).

## Limitations

- **Survivors-only universe.** Silva et al. keep 348 of 3,799 NYSE stocks with a complete
  1986 to 2011 history, which excludes every firm that failed in the crises they study. This repo
  adds a second layer: its candidate list is a directory of stocks listed today, so 1,575 symbols
  give 377 survivors, and 360 pass the data-quality checks. Neither layer is corrected
  ([`phase0_universe.json`](paper3_market_modularity/results/phase0_universe.json),
  [`phase1_returns.json`](paper3_market_modularity/results/phase1_returns.json),
  [`paper3_market_modularity/CLAUDE.md`](paper3_market_modularity/CLAUDE.md) §9 D1).
- **The modularity-matrix indicators did not hold up out of sample.** A detector was trained
  before 2002 and tested after (27 crisis days in the test period). There, the market-wide
  component alone scores AUC 0.730, and adding `μ₁(B)`, `μ_N(B)` or Louvain `Q` lowers it to
  between 0.629 and 0.719
  ([`reports/progress_report.tex`](reports/progress_report.tex), finding 4,
  [`reports/probe/incremental_auc.json`](reports/probe/incremental_auc.json)).
- **No trading-cost model.** Every P&L figure is a gross cumulative log-return from a single
  pass, with no costs, slippage or Sharpe ratio. Paper 1's rule trades 7 stocks through one crash.
- **Paper 1's detection results rest on one event.** A sliding-event null puts COVID at the
  76th percentile for `λ₂` (p = 0.243) and the 66th for `μ_N(B)` (p = 0.345)
  ([`modularity_indicator/scores_significance.csv`](modularity_indicator/scores_significance.csv)).
- **TICC is partial.** Segments are 400 observations throughout, instead of the paper's
  `100·K`. The tables come from a single seed, and the scalability figure is a timing proxy
  ([`paper2_ticc/CLAUDE.md`](paper2_ticc/CLAUDE.md) §5 and §6).

## Repo map

| Path | Contents |
|---|---|
| [`paper1_gmrf_laplacian/`](paper1_gmrf_laplacian/) | Cardoso & Palomar: solver, Algorithms 1 and 2, four experiments, [engineering notes](paper1_gmrf_laplacian/ENGINEERING_NOTES.md). |
| [`paper2_ticc/`](paper2_ticc/) | Hallac et al.: TICC solver, baselines, four experiments on synthetic data. |
| [`paper3_market_modularity/`](paper3_market_modularity/) | Silva et al.: data pipeline, Phases 0 to 9, the [34-item audit](paper3_market_modularity/PITFALLS.md), a generated [replication report](paper3_market_modularity/results/REPLICATION_REPORT.md). |
| [`modularity_indicator/`](modularity_indicator/) | Original study: can the modularity matrix give an equivalent of the Fiedler value? Answer, negative, in [`FINDINGS.md`](modularity_indicator/FINDINGS.md). |
| [`modularity_graph_learning/`](modularity_graph_learning/) | Prof. Anguluri's proposal, Parts I and II: lemma tests, degree-rule sweep, real and synthetic market runs, bound check. |
| [`reports/`](reports/) | Write-ups as LaTeX and PDF, plus [`probe/`](reports/probe/), spectral evidence over all 6,315 Paper 3 networks. Index in [`reports/README.md`](reports/README.md). |
| [`docs/`](docs/) | The three source papers as PDFs. |

Each paper folder is self-contained and shares no code with the others.

## How to run

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or requirements-lock.txt for exact versions
./run_tests.sh                         # all four test suites
```

`run_tests.sh` runs four suites: the Paper 1 solver checks (4 assertions), Paper 2 (3 tests),
Paper 3 (48 tests) and `modularity_graph_learning` (34 tests). A single root-level `pytest`
does not work. The folders have identically named subpackages (`solver/`, `utils/`, `tests/`,
`data/`), so the script runs each suite in its own process.

Regenerating results:

| Command | Writes |
|---|---|
| `cd paper1_gmrf_laplacian && python exp1_preprocessing.py` (then `exp2_kcomponent.py`, `exp3_timevarying.py`, `exp4_trading.py`) | `figures/fig1..4*.png`; `exp3` caches `data/lam2_series.npy` |
| `cd paper2_ticc && python experiments/exp1_table1_f1.py` (then `exp2`, `exp3`, `exp4`) | `results/*.json` |
| `cd paper3_market_modularity && python run_phases.py 1 9` | `results/phase1..8_*.json`, `results/series/`, `results/tables/`, `figures/` |
| `cd paper3_market_modularity && python experiments/exp9_report.py` | `results/REPLICATION_REPORT.md` and the notebook |
| `cd modularity_indicator && python build_series.py && python evaluate.py && python robustness.py && python significance.py` | `series.parquet`, `scores*.csv` |
| `python reports/probe/spectral_probe.py` then `python reports/probe/duality.py` | `reports/probe/spectral_probe.parquet`, `*_auc.json` |

Checking the reports against the data:

```bash
python reports/probe/check_numbers.py                # compares all 91 values in the 19 Aug report; exits non-zero on a mismatch
python modularity_indicator/report_numbers.py        # re-derives every number in the 8 Sep report
python modularity_graph_learning/report_numbers.py   # re-derives the numbers in the Oct notes (--part2 for Part II)
```

**Data.** Prices are Yahoo Finance adjusted closes fetched with `yfinance`, used for academic
replication. **The price panels and the learned-graph caches are committed on purpose, so the
reports' numbers can be re-checked without a fresh download, and so later Yahoo revisions
cannot change the results.** The panels are `paper3_market_modularity/data/panel_prices.parquet`,
the two CSVs in `paper1_gmrf_laplacian/data/` and `modularity_graph_learning/sp500_index.csv`.
The caches are the `.npy` files in `paper1_gmrf_laplacian/data/` and `modularity_graph_learning/`.
Larger intermediates (`edges.npy`, `returns.npy`, `partitions.npy`, `mixing.npz`) are gitignored
and rebuilt by `run_phases.py 1 3`. The prices are not offered as a dataset. To rebuild them from
source, run each folder's `data/fetch_data.py`.

## Reports

- [`reports/parts1_2_report.pdf`](reports/parts1_2_report.pdf): Parts I and II of Prof. Anguluri's
  proposal, 28 pages. The main current write-up.
- [`reports/2026-10-27_part1_lemma.pdf`](reports/2026-10-27_part1_lemma.pdf): Part I note, the
  lemma with proofs and numerical checks.
- [`reports/2026-10-18_proposal_issues.pdf`](reports/2026-10-18_proposal_issues.pdf): three issues
  raised before starting the proposal, including the Fig 2 repair.
- [`reports/2026-09-08_modularity_equivalence.pdf`](reports/2026-09-08_modularity_equivalence.pdf):
  the modularity-matrix and Laplacian identity, and why the indicator search came out negative.
- [`reports/2026-08-19_discrepancy_explained.pdf`](reports/2026-08-19_discrepancy_explained.pdf):
  the three-paper exploration, built up from Silva's own definitions. Its §9 is superseded and
  says so.
- [`reports/progress_report.pdf`](reports/progress_report.pdf): dated working log.
- [`paper3_market_modularity/results/REPLICATION_REPORT.md`](paper3_market_modularity/results/REPLICATION_REPORT.md):
  claim-by-claim comparison with Silva et al.
