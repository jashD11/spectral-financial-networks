# SC 663 course project: code

Jash Dalal, 23B1522. Report: `report/SC663_23B1522_Jash_Dalal.pdf`.

This folder runs on its own. It imports nothing from the rest of the repository.

## Running it

```bash
./demo.sh        # about 1.5 min: tests, solver check, one Part A data set, all of Part B, rebuild the PDF
./run_all.sh     # about 70 min: every result from scratch, then the PDF
./build_pdf.sh   # about 10 s: compile report/report.tex only
python demo_one.py hub partial_orth 20 3   # one data set of any Part A setting (after `source env.sh`)
```

The scripts set single-threaded BLAS, which `common.py` requires. They use the repository's `.venv` if it exists, or `python3` otherwise; set `PY=...` to use another interpreter. `WORKERS=n` sets the number of processes (default 6).

To install the packages: `pip install -r requirements.txt` (Python 3.12). The PDF needs [tectonic](https://tectonic-typesetting.github.io).

## What makes what

| Script | Produces | Used in the report |
|---|---|---|
| `generators.py` | Erdős–Rényi and hub networks; Q by diagonal dominance and partial orthogonalization (Córdoba et al. 2020, Alg. 1 and 2), unit diagonal, λ_min matched | Part A design, Table 1 |
| `glasso_admm.py`, `estimators.py` | Own ADMM graphical lasso, reweighted (log-sum MM) solver, neighbourhood selection, refit, BIC, CV | everywhere |
| `check_sklearn.py` | Own ADMM against `sklearn.covariance.graphical_lasso` on one example | Section 1 |
| `a_simulation.py` | 240 data sets (2 networks × 2 Q × N = 20, 100, 400 × 20 runs, **Q fixed** per setting), all fits | Figure 1, Table 2 |
| `a_summary.py`, `a_why.py` | Means, paired differences, false-edge analysis, detection by edge strength | Part A text |
| `b_lambda.py` | λ with the best F1 on simulated data at the NIFTY panel's p = 50, N = 739 | Part B λ, Figure 2 right |
| `b_nifty.py` | NIFTY 50 fits at that λ, 50 half-samples, market sensitivity, matched simulation | Part B, Figure 2 left, Table 3 |
| `c2_matched.py` | Plain against reweighted graphical lasso at matched edge counts (E-R, dominance, N = 100) | Part C2, Table 4 |
| `laplacian_aside.py` | ℓ1 against log-sum on the Laplacian-constrained model | Appendix B |
| `grid_probe.py` | Timing probe that set the reweighted penalty grid (already run) | Appendix A |
| `make_report_assets.py` | `report/numbers.tex`, every table and figure | all numbers |
| `data/fetch_nifty.py` | The frozen returns in `data/` (Yahoo Finance; already run) | Part B data |

Every number in `report/report.tex` is a macro in `report/numbers.tex` or a cell of a generated table. None are typed by hand.

Outputs are in `results/`. Logs are in `results/*.log`. Solver flags are recorded for every fit (ADMM convergence, MM step cap, iteration budget, refit failure, increases of the objective F).
