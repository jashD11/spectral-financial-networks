"""Turn sc663/results/*.csv into the markdown tables of reports/sc663_pilot.md.

Usage: python sc663/build_tables.py     (writes sc663/results/tables/*.md and prints them)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "tables")
os.makedirs(OUT, exist_ok=True)
NS = (20, 100, 400)
EPSS = (0.001, 0.01)


def md(rows, head):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def emit(name, text):
    with open(os.path.join(OUT, name + ".md"), "w") as fh:
        fh.write(text + "\n")
    print(f"\n### {name}\n{text}")


def rd(name):
    return pd.read_csv(os.path.join(RES, name))


def g(x, n=3):
    return f"{x:.{n}g}"


def boolcol(s):
    return s.astype(str).str.lower().eq("true")


# ------------------------------------------------------------- 1, 2
d = rd("exp1_identity.csv")
emit("t1", md([[f"{r.beta:g}", f"{r.max_abs_w_diff:.2e}", r.edges_a, r.edges_b, r.support_mismatch,
                f"{r.success_a} / {r.success_b}", f"{r.nit_a} / {r.nit_b}"] for r in d.itertuples()],
              ["beta", "max abs weight diff", "edges, Problem 1 at beta", "edges, beta = 0 on S + (beta/2) I",
               "support mismatches", "L-BFGS-B success (both)", "iterations (both)"]))
d = rd("exp2_limit.csv")
emit("t2", md([[f"{r.beta:g}", f"{r.predicted:.3e}", f"{r.w_min:.3e}", f"{r.w_median:.3e}", f"{r.w_max:.3e}",
                f"{r.min_over_pred:.3f}", f"{r.median_over_pred:.3f}", f"{r.max_over_pred:.3f}", r.zero_edges, r.success]
               for r in d.itertuples()],
              ["beta", "2/(beta p)", "min w", "median w", "max w", "min / pred", "median / pred", "max / pred",
               "zero edges", "success"]))
emit("t2b", md([[f"{r.beta:g}", f"{r.ying_threshold:.1f}", r.ying_applies, f"{r.ying_bound:.3e}", f"{r.w_min:.3e}", r.w_min_ge_bound,
                 f"{r.kkt_active:.1e}"] for r in d.itertuples()],
               ["beta", "Thm 3.1 threshold", "beta above threshold", "Thm 3.1 lower bound", "min w", "min w >= bound",
                "largest abs gradient, active edges"]))

# ------------------------------------------------------------- 3a
fa = rd("exp3a_fits.csv")
sa = rd("exp3a_solves.csv")
fa["disc"] = boolcol(fa.ever_disconnected)
fa["unconv"] = fa.method.eq("logsum") & ~boolcol(fa.mm_converged)
for N in NS:
    a = fa[(fa.N == N) & (fa.method == "l1")].groupby("par")
    rows = [[f"{k:g}", f"{v.edges.mean():.1f}", f"{v.tpr.mean():.3f}", f"{v.fpr.mean():.3f}", f"{v.f1.mean():.3f}",
             f"{(v.comps > 1).sum()}/{len(v)}", int(v.n_fail.sum())] for k, v in a]
    emit(f"t3a_l1_{N}", md(rows, ["beta", "edges", "TPR", "FPR", "F1", "disconnected fits", "L-BFGS-B failures"]))
    pars = sorted(fa[(fa.method == "logsum")].par.unique())
    rows = []
    for lam in pars:
        r = [f"{lam:g}"]
        for e in EPSS:
            v = fa[(fa.N == N) & (fa.method == "logsum") & (fa.par == lam) & np.isclose(fa.eps.astype(float), e)]
            r += [f"{v.edges.mean():.1f}", f"{v.tpr.mean():.3f}", f"{v.fpr.mean():.3f}", f"{v.f1.mean():.3f}",
                  f"{int(v.disc.sum())}/{len(v)}", f"{int(v.unconv.sum())}"]
        rows.append(r)
    emit(f"t3a_ls_{N}", md(rows, ["lam"] + [f"{c} (eps {e:g})" for e in EPSS for c in ("edges", "TPR", "FPR", "F1", "disc.", "MM cap")]))

rows = []
for N in NS:
    sub = fa[fa.N == N]
    te = sub.true_edges.mean()
    base = sub[(sub.method == "l1") & (sub.par == 0)]

    def line(label, par_txt, v):
        return [N, f"{te:.1f}", label, par_txt, f"{v.edges.mean():.1f}", f"{v.tpr.mean():.3f}", f"{v.fpr.mean():.3f}",
                f"{v.f1.mean():.3f} ({v.f1.std(ddof=1) / np.sqrt(len(v)):.3f})", f"{int((v.comps > 1).sum())}/{len(v)}"]

    rows.append(line("beta = 0 (MLE, MM start)", "", base))
    l1 = sub[(sub.method == "l1") & (sub.par > 0)]
    k = l1.groupby("par").f1.mean().idxmax()
    rows.append(line("l1, best beta > 0", f"{k:g}", l1[l1.par == k]))
    for e in EPSS:
        ls = sub[(sub.method == "logsum") & np.isclose(sub.eps.astype(float), e)]
        k = ls.groupby("par").f1.mean().idxmax()
        rows.append(line(f"log-sum, eps {e:g}, best lam", f"{k:g}", ls[ls.par == k]))
emit("t3a_best", md(rows, ["N", "true edges", "method", "chosen par (oracle, best mean F1)", "edges", "TPR", "FPR", "F1 (SE)", "disconnected"]))

# Edge-count monotonicity along the grid, per seed
rows = []
for N in NS:
    for lab, q in (("l1, edges rise with beta", ("l1", None)), ("log-sum eps 0.001, edges fall with lam", ("logsum", 0.001)),
                   ("log-sum eps 0.01, edges fall with lam", ("logsum", 0.01))):
        m, e = q
        sub = fa[(fa.N == N) & (fa.method == m)]
        if e is not None:
            sub = sub[np.isclose(sub.eps.astype(float), e)]
        viol, steps = 0, 0
        for s, v in sub.groupby("seed"):
            x = v.sort_values("par").edges.values
            dif = np.diff(x)
            steps += len(dif)
            viol += int(np.sum(dif < 0)) if m == "l1" else int(np.sum(dif > 0))
        rows.append([N, lab, f"{viol} of {steps}"])
emit("t3a_mono", md(rows, ["N", "direction tested", "grid steps violating it"]))


def mono_summary(f, s, tag):
    ls = f[f.method == "logsum"]
    conn = ls[~boolcol(ls.ever_disconnected)]
    disc = ls[boolcol(ls.ever_disconnected)]
    conv = boolcol(ls.mm_converged)
    return [tag, len(f), len(s), int((~boolcol(s.success)).sum()), len(ls), int((~conv).sum()),
            f"{int(conn.n_inc.sum())} ({int((conn.n_inc > 0).sum())} fits)",
            f"{int(conn.n_inc_rel.sum())}", f"{conn.max_inc.max():.1e}" if len(conn) else "n/a",
            len(disc), f"{int(disc.n_inc.sum())}" if len(disc) else "0"]


fb = rd("exp3b_fits.csv")
sb = rd("exp3b_solves.csv")
emit("t3_flags", md([mono_summary(fa, sa, "3(a) synthetic"), mono_summary(fb, sb, "3(b) real S")],
                    ["item", "fits", "L-BFGS-B solves", "solves with success = False", "log-sum fits", "fits that hit the 50-iteration cap",
                     "strict F increases, connected fits", "of those above 1e-9 relative", "largest F change, connected fits (negative = always fell)",
                     "fits with a disconnected iterate", "F increases in those fits"]))


def kkt_rows(item, ls):
    d = boolcol(ls.ever_disconnected)
    out = []
    for lab, v in (("never disconnected, lam <= 0.3", ls[~d & (ls.par <= 0.3)]), ("never disconnected, lam >= 1", ls[~d & (ls.par >= 1)]),
                   ("disconnected at some iterate", ls[d])):
        if len(v):
            out.append([item, lab, len(v), f"{v.kkt_active.max():.1e}", f"{v.kkt_active.median():.1e}", int((v.kkt_active > 1e-2).sum()), f"{v.kkt_zero_min.min():.1e}"])
    return out


emit("t3_kkt", md(kkt_rows("3(a)", fa[fa.method == "logsum"]) + kkt_rows("3(b)", fb[fb.method == "logsum"]),
                  ["item", "fits", "count", "largest abs gradient on active edges", "median of that", "fits above 1e-2", "smallest gradient on zero edges"]))

# ------------------------------------------------------------- 3b
rows = [[f"{r.par:g}", r.edges, r.edges_1e4, f"{r.within * 100:.1f}%", r.comps, int(r.n_fail)] for r in fb[fb.method == "l1"].sort_values("par").itertuples()]
emit("t3b_l1", md(rows, ["beta", "edges (w > 0)", "edges (w > 1e-4)", "within-sector share", "components", "L-BFGS-B failures"]))
rows = []
for r in fb[fb.method == "logsum"].sort_values(["eps", "par"]).itertuples():
    rows.append([f"{float(r.eps):g}", f"{r.par:g}", r.edges, r.edges_1e4, f"{r.within * 100:.1f}%", r.comps, r.mm_iters, r.mm_converged, int(r.n_fail)])
emit("t3b_ls", md(rows, ["eps", "lam", "edges (w > 0)", "edges (w > 1e-4)", "within-sector share", "components", "MM iterations", "MM converged", "L-BFGS-B failures"]))

# ------------------------------------------------------------- 4
d = rd("exp4_compare.csv")
emit("t4", md([[r.admm, r.sklearn, f"{r.max_abs_Q_diff:.2e}", r.both, r.admm_only, r.sklearn_only, f"{r.jaccard:.3f}", r.sklearn_n_iter, r.sklearn_conv_warning]
               for r in d.itertuples()], ["ADMM", "sklearn", "max abs Q difference", "edges in both", "ADMM only", "sklearn only", "Jaccard", "sklearn iterations", "sklearn convergence warning"]))
j = json.load(open(os.path.join(RES, "exp4_diagnostics.json")))
rows = [[k, f"{v['diag_resid']:.1e}", f"{v['diag_resid_if_penalised']:.3f}", f"{v['off_active_viol']:.1e}", f"{v['off_zero_viol']:.1e}", f"{v['objective']:.8f}", v["edges"]]
        for k, v in j.items() if isinstance(v, dict)]
emit("t4b", md(rows, ["solver", "max abs (inv Q - S) on diagonal", "same, if the diagonal were penalised", "off-diag KKT, active", "off-diag KKT, zero", "objective", "edges"]))
print("\nexp4 lam", j["lam"], "N", j["N"])

# ------------------------------------------------------------- 5
gr = rd("exp5_grid.csv")
sg = rd("exp5_solves.csv")
tr = rd("exp5_truth.csv")
gr["eps"] = gr.eps.astype(float)
gr["key"] = gr.method + gr.eps.fillna(0).astype(str)
idx = gr.groupby(["N", "seed", "key"]).bic.idxmin()
sel = gr.loc[idx]
tags = [("plain", "plain0.0"), ("reweighted, eps 0.001", "reweighted0.001"), ("reweighted, eps 0.01", "reweighted0.01")]
rows, prows = [], []
for N in NS:
    for lab, key in tags:
        v = sel[(sel.N == N) & (sel.key == key)]
        se = lambda c: v[c].std(ddof=1) / np.sqrt(len(v))
        rows.append([N, lab, f"{v.edges.mean():.1f}", f"{v.tpr.mean():.3f}", f"{v.fpr.mean():.3f}", f"{v.f1.mean():.3f} ({se('f1'):.3f})",
                     f"{v.bias.mean():.3f} ({se('bias'):.3f})", f"{int(boolcol(v.at_boundary).sum())}/{len(v)}", f"{int(boolcol(v.at_low_edge).sum())}/{len(v)}"])
    base = sel[(sel.N == N) & (sel.key == "plain0.0")].set_index("seed")
    for lab, key in tags[1:]:
        v = sel[(sel.N == N) & (sel.key == key)].set_index("seed")
        df = (v.f1 - base.f1)
        db = (v.bias.abs() - base.bias.abs())
        prows.append([N, lab, f"{df.mean():+.3f} ({df.std(ddof=1) / np.sqrt(len(df)):.3f})", f"{int((df > 0).sum())} / {int((df == 0).sum())} / {int((df < 0).sum())}",
                      f"{db.mean():+.3f} ({db.std(ddof=1) / np.sqrt(len(db)):.3f})", f"{int((db < 0).sum())} of {len(db)}"])
emit("t5", md(rows, ["N", "method", "edges", "TPR", "FPR", "F1 (SE)", "bias (SE)", "BIC at either grid edge", "BIC at lowest penalty on grid"]))
emit("t5_paired", md(prows, ["N", "reweighted vs plain", "F1 change (SE)", "seeds better / tied / worse", "change in abs(bias) (SE), negative = less biased", "seeds with smaller abs(bias)"]))
rw = gr[gr.method == "reweighted"]
disc = boolcol(rw.mm_converged)
emit("t5_flags", md([[len(gr), len(sg), int((~boolcol(gr.admm_all_converged)).sum()), int(boolcol(gr.pd_guard).sum()), len(rw), int((~disc).sum()), int(boolcol(rw.budget_hit).sum()),
                      f"{int(rw.n_inc.sum())} ({int((rw.n_inc > 0).sum())} fits)", int(rw.n_inc_rel.sum()), f"{rw.max_inc.max():.1e}"]],
                    ["grid fits", "ADMM solves", "fits with a non-converged ADMM solve", "fits where the PD guard fired", "reweighted fits", "MM not converged (50-iteration cap or budget)", "stopped by the 500,000 ADMM iteration budget",
                     "strict F increases", "of those above 1e-9 relative", "largest F change"]))
# Secondary view: the penalty with the best mean F1 along the grid (uses the truth, not available in practice).
rows = []
for N in NS:
    for lab, key in tags:
        v = gr[(gr.N == N) & (gr.key == key)]
        k = v.groupby("frac").f1.mean().idxmax()
        w = v[v.frac == k]
        rows.append([N, lab, f"{k:.3g}", f"{w.edges.mean():.1f}", f"{w.tpr.mean():.3f}", f"{w.fpr.mean():.3f}",
                     f"{w.f1.mean():.3f} ({w.f1.std(ddof=1) / np.sqrt(len(w)):.3f})", f"{w.bias.mean():.3f} ({w.bias.std(ddof=1) / np.sqrt(len(w)):.3f})"])
emit("t5_oracle", md(rows, ["N", "method", "penalty / lmax (best mean F1, oracle)", "edges", "TPR", "FPR", "F1 (SE)", "bias (SE)"]))
emit("t5_truth", md([[f"{tr.true_edges.mean() :.1f}", f"{tr.lmin.min():.3f} to {tr.lmin.max():.3f}", f"{tr.scaled_q_min.min():.3f}", f"{tr.scaled_q_median.mean():.3f}", f"{tr.scaled_q_max.max():.3f}"]],
                    ["mean true edges", "lambda_min(Q), range", "min scaled abs(q_ij)", "mean of median scaled abs(q_ij)", "max scaled abs(q_ij)"]))

# ------------------------------------------------------------- 6
d = rd("exp6_runtime.csv")


def cell(x, n=0):
    return "n/a" if pd.isna(x) else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


emit("t6", md([[r.solver, r.p, r.data, f"{r.median_s:.3f}", f"{r.min_s:.3f} to {r.max_s:.3f}", cell(r.inner_solves), cell(r.all_success), cell(r.converged)] for r in d.itertuples()],
              ["solver", "p", "data", "median s per fit", "range, 3 repeats", "inner solves / ADMM iterations", "all L-BFGS-B success", "converged"]))
