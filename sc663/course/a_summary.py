"""First summaries of the Part A and C2 simulation, from results/a_grid.csv.

Writes a_summary.csv (one row per setting, estimator and tuning rule, averaged over
seeds), a_paths.csv (per-setting path quality for glasso and NS) and a_flags.csv, and
prints the same tables. Figures and report tables are built from these later.
"""
import os

import numpy as np
import pandas as pd

from common import RESULTS

SETTING = ["network", "q_method", "N"]
RUN = SETTING + ["seed"]
FPR_REF = 0.05


def is_true(col):
    return col.astype(str) == "True"


def load():
    d = pd.read_csv(os.path.join(RESULTS, "a_grid.csv"))
    d["eps"] = pd.to_numeric(d["eps"], errors="coerce")
    d["sel_bic"], d["sel_cv"] = is_true(d["selected_bic"]), is_true(d["selected_cv"])
    return d


def selected(d):
    """One row per dataset, estimator, rule (and eps for reweighted)."""
    out = []
    for name, sub in (("bic", d[d.sel_bic]), ("cv", d[d.sel_cv])):
        s = sub.copy()
        s["tuning"] = name
        out.append(s)
    s = pd.concat(out, ignore_index=True)
    s["eps"] = s["eps"].fillna(0.0)
    s["hit_low"] = s.grid_index == s.grid_size - 1
    s["hit_high"] = s.grid_index == 0
    return s


def summarise(s):
    keys = SETTING + ["estimator", "eps", "tuning"]
    g = s.groupby(keys)
    t = g.agg(runs=("seed", "count"), edges=("edges", "mean"), tpr=("tpr", "mean"), fpr=("fpr", "mean"), f1=("f1", "mean"),
              f1_se=("f1", lambda x: x.std(ddof=1) / np.sqrt(len(x))), bias=("bias", "mean"), bias_detected=("bias_detected", "mean"),
              hit_low=("hit_low", "mean"), hit_high=("hit_high", "mean")).reset_index()
    return t


def tpr_at(sub, ref):
    """TPR at the given FPR, read off one dataset's path (FPR ascending, joined linearly)."""
    p = sub.sort_values("fpr")
    fpr, tpr = np.r_[0.0, p.fpr.values], np.r_[0.0, p.tpr.values]
    return np.nan if fpr.max() < ref else float(np.interp(ref, fpr, tpr))


def paths(d):
    """Quality of the whole path, free of any tuning rule."""
    rows = []
    for key, sub in d[d.estimator.isin(["glasso", "ns"])].groupby(RUN + ["estimator"]):
        rows.append(dict(zip(RUN + ["estimator"], key), best_f1=sub.f1.max(), tpr_at_fpr=tpr_at(sub, FPR_REF)))
    r = pd.DataFrame(rows)
    return r.groupby(SETTING + ["estimator"]).agg(best_f1=("best_f1", "mean"), tpr_at_fpr=("tpr_at_fpr", "mean"),
                                                  n_tpr=("tpr_at_fpr", "count")).reset_index()


def flags(d):
    r = d[d.estimator == "reweighted"]
    p = d[d.estimator == "glasso"]
    rows = []
    for N, sub in r.groupby("N"):
        full = sub[sub.rule == "bic"]
        rows.append(dict(N=N, rw_fits=len(full), rw_budget=int(is_true(full.budget_hit).sum()), rw_mm_cap=int((~is_true(full.mm_converged)).sum()),
                         rw_admm_nonconv=int((~is_true(full.admm_converged)).sum()), rw_f_inc_rel=int((pd.to_numeric(full.n_inc_rel) > 0).sum()),
                         rw_refit_failed=int((~is_true(full.refit_ok)).sum()),
                         glasso_admm_nonconv=int((~is_true(p[p.N == N].admm_converged)).sum()),
                         glasso_refit_failed=int((~is_true(p[p.N == N].refit_ok)).sum()), glasso_fits=int((p.N == N).sum()),
                         ns_lasso_warn_max=int(pd.to_numeric(d[(d.estimator == "ns") & (d.N == N)].lasso_warnings).max())))
    return pd.DataFrame(rows)


def truth():
    t = pd.read_csv(os.path.join(RESULTS, "a_truth.csv"))
    return t.groupby(["network", "q_method"]).agg(true_edges=("true_edges", "mean"), lmin_before=("lmin_before", "median"), lmin_after=("lmin_after", "median"),
                                                 q_min=("q_min", "median"), q_median=("q_median", "median"), q_max=("q_max", "median")).reset_index()


def main():
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 50, "display.float_format", lambda x: f"{x:.3f}")
    d = load()
    s = summarise(selected(d))
    p = paths(d)
    f = flags(d)
    tr = truth()
    s.to_csv(os.path.join(RESULTS, "a_summary.csv"), index=False)
    p.to_csv(os.path.join(RESULTS, "a_paths.csv"), index=False)
    f.to_csv(os.path.join(RESULTS, "a_flags.csv"), index=False)
    print("TRUE NETWORKS (medians over datasets)\n", tr.to_string(index=False), "\n")
    print("SELECTED MODELS\n", s.to_string(index=False), "\n")
    print(f"PATH QUALITY (best F1 on the path; TPR at FPR = {FPR_REF})\n", p.to_string(index=False), "\n")
    print("SOLVER FLAGS\n", f.to_string(index=False))


if __name__ == "__main__":
    main()
