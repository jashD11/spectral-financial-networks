"""Figures, tables and numbers.tex for the report, from the CSV files in results/.

Every number quoted in report/report.tex is a macro defined here or a cell of a table
written here. Run after a_simulation.py, a_summary.py, a_why.py, b_lambda.py,
b_nifty.py, c2_matched.py, laplacian_aside.py and check_sklearn.py.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from common import HERE, RESULTS  # noqa: E402
from data.nifty_tickers import SECTORS  # noqa: E402

OUT = os.path.join(HERE, "report")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
N_COLOR = {20: BLUE, 100: ORANGE, 400: AQUA}
INK, MUTED, GRID = "#0b0b0b", "#6b6a63", "#e1e0d9"
NET = {"er": "Erd\\H{o}s-R\\'enyi", "hub": "Hub"}
NET_PLAIN = {"er": "Erdos-Renyi", "hub": "Hub"}
QM = {"dominance": "dominance", "partial_orth": "partial orth."}
SHORT = {"Financials": "Fin.", "Materials": "Mat.", "Consumer": "Cons.", "Industrials": "Ind.", "Telecom": "Tel."}
SETTINGS = [(n, m) for n in ("er", "hub") for m in ("dominance", "partial_orth")]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False, "pdf.fonttype": 42})

macros = {}


def num(name, value, fmt="{:.2f}"):
    if not name.isalpha():
        raise ValueError(name)
    text = fmt.format(value) if not isinstance(value, str) else value
    if text[:1] in "+-":
        text = f"${text}$"          # a minus sign, not a hyphen
    macros[name] = text


def rd(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def write(name, text):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)
    print("wrote", name)


# ------------------------------------------------------------------ Part A
def fig_roc(grid):
    d = grid[grid.estimator.isin(["glasso", "ns"])]
    m = d.groupby(["network", "q_method", "N", "estimator", "grid_index"])[["tpr", "fpr"]].mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.6), sharey=True)
    for ax, (net, qm) in zip(axes, SETTINGS):
        for N in (20, 100, 400):
            for est, ls in (("glasso", "-"), ("ns", "--")):
                s = m[(m.network == net) & (m.q_method == qm) & (m.N == N) & (m.estimator == est)].sort_values("fpr")
                ax.plot(s.fpr, s.tpr, ls=ls, color=N_COLOR[N], lw=1.2)
        ax.set_xlim(0, 0.3)
        ax.set_ylim(0, 1)
        ax.set_title(f"{NET_PLAIN[net]}, {QM[qm]}", fontsize=7)
        ax.set_xlabel("false positive rate")
        ax.grid(color=GRID, lw=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("true positive rate")
    handles = [plt.Line2D([], [], color=N_COLOR[N], lw=1.2, label=f"N = {N}") for N in (20, 100, 400)]
    handles += [plt.Line2D([], [], color=MUTED, ls="-", lw=1.2, label="graphical lasso"),
                plt.Line2D([], [], color=MUTED, ls="--", lw=1.2, label="neighbourhood sel.")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_roc.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_roc.pdf")


def tab_truth(truth):
    """One Q per setting (handout v2), read straight from the generator with Q_SEED."""
    import a_simulation as a
    import generators as g
    from common import edges_of
    if truth.groupby(["network", "q_method"]).true_edges.nunique().max() != 1:
        raise SystemExit("a_truth.csv has more than one Q per setting")
    iu = edges_of(a.P)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"network & $Q$ method & edges & $\lambda_{\min}$ raw & $\lambda_{\min}$ used & mean $|q_{ij}|$ & min $|q_{ij}|$ & max $|q_{ij}|$ \\",
             r"\midrule"]
    for net, qm in SETTINGS:
        A, Q, rec = g.matched_precision(net, qm, a.Q_SEED, a.P)
        q = np.abs(Q[iu][A[iu]])
        lines.append(f"{NET[net]} & {QM[qm]} & {int(A[iu].sum())} & {rec['lmin_before']:.3f} & {rec['lmin_after']:.3f} & "
                     f"{q.mean():.3f} & {q.min():.3f} & {q.max():.3f} \\\\")
        key = {"er": "ER", "hub": "Hub"}[net] + {"dominance": "Dom", "partial_orth": "PO"}[qm]
        num(f"qMean{key}", q.mean())
        num(f"lminRaw{key}", rec["lmin_before"], "{:.3f}")
        num(f"lminUsed{key}", rec["lmin_after"], "{:.3f}")
        num(f"edges{key}", int(A[iu].sum()), "{:d}")
        num(f"weak{key}", int((q < 0.1).sum()), "{:d}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_truth.tex", "\n".join(lines) + "\n")


def tab_f1(s):
    s = s.copy()
    s["key"] = s.estimator + "_" + s.tuning
    s = s[(s.estimator != "reweighted") | (s.eps == 1e-3)]
    cols = ["glasso_bic", "glasso_cv", "ns_bic", "ns_cv", "reweighted_bic", "reweighted_cv"]
    lines = [r"\begin{tabular}{llrcccccccc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{graphical lasso} & \multicolumn{2}{c}{neighbourhood sel.} & \multicolumn{2}{c}{reweighted (C2)} & \multicolumn{2}{c}{bias, BIC} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"network & $Q$ & $N$ & BIC & CV & BIC & CV & BIC & CV & lasso & rew. \\", r"\midrule"]
    for net, qm in SETTINGS:
        for N in (20, 100, 400):
            sub = s[(s.network == net) & (s.q_method == qm) & (s.N == N)].set_index("key")
            f1 = sub.f1.reindex(cols)
            best = f1.max()
            cells = []
            for c in cols:
                v = f"{f1[c]:.2f}"
                if f1[c] >= best - 1e-12:
                    v = r"\textbf{" + v + "}"
                if max(sub.loc[c, "hit_low"], sub.loc[c, "hit_high"]) >= 0.25:
                    v += r"$^\dagger$"
                cells.append(v)
            cells += [f"${sub.loc['glasso_bic', 'bias']:+.2f}$", f"${sub.loc['reweighted_bic', 'bias']:+.2f}$"]
            lab = f"{NET_PLAIN[net] if net == 'hub' else 'E-R'} & {'dom.' if qm == 'dominance' else 'p.o.'}" if N == 20 else " & "
            lines.append(f"{lab} & {N} & " + " & ".join(cells) + r" \\")
        if (net, qm) != SETTINGS[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_f1.tex", "\n".join(lines) + "\n")
    num("seMax", s.f1_se.max())


def part_a_numbers(s, paired, errors, flags, timing, grid):
    sel = lambda net, qm, N, key, col: float(s[(s.network == net) & (s.q_method == qm) & (s.N == N) & (s.estimator + "_" + s.tuning == key)
                                               & ((s.estimator != "reweighted") | (s.eps == 1e-3))][col].iloc[0])
    p = paired[paired.measure == "best_on_path"].set_index(["network", "q_method", "N"])
    pb = paired[paired.measure == "bic"].set_index(["network", "q_method", "N"])
    num("pathHubTwentyDom", p.loc[("hub", "dominance", 20), "glasso_minus_ns"], "{:.2f}")
    num("pathHubTwentyPO", p.loc[("hub", "partial_orth", 20), "glasso_minus_ns"], "{:.2f}")
    num("pathHubHundredDom", p.loc[("hub", "dominance", 100), "glasso_minus_ns"], "{:.2f}")
    num("pathERFourDom", -p.loc[("er", "dominance", 400), "glasso_minus_ns"], "{:.2f}")
    num("pathERFourPO", -p.loc[("er", "partial_orth", 400), "glasso_minus_ns"], "{:.2f}")
    num("winsERFourDom", int(p.loc[("er", "dominance", 400), "ns_wins"]), "{:d}")
    num("winsHubTwentyDom", int(p.loc[("hub", "dominance", 20), "glasso_wins"]), "{:d}")
    num("winsHubHundredPO", int(p.loc[("hub", "partial_orth", 100), "glasso_wins"]), "{:d}")
    num("bicHubFourDom", pb.loc[("hub", "dominance", 400), "glasso_minus_ns"], "{:.2f}")
    num("pathSeMax", p["se"].max(), "{:.3f}")
    e = errors.groupby(["network", "q_method", "N", "estimator"]).fp_two_hop_share.mean()
    num("twoHopERglasso", 100 * e.loc[("er", "dominance", 400, "glasso")], "{:.0f}")
    num("twoHopERns", 100 * e.loc[("er", "dominance", 400, "ns")], "{:.0f}")
    num("twoHopHubglasso", 100 * e.loc[("hub", "dominance", 400, "glasso")], "{:.0f}")
    num("twoHopHubns", 100 * e.loc[("hub", "dominance", 400, "ns")], "{:.0f}")
    num("twoHopBaseER", 100 * errors[errors.network == "er"].two_hop_pairs_share.mean(), "{:.0f}")
    num("twoHopBaseHub", 100 * errors[errors.network == "hub"].two_hop_pairs_share.mean(), "{:.0f}")
    num("maxFOneTwenty", s[s.N == 20].f1.max())
    nsb = s[(s.estimator == "ns") & (s.tuning == "bic") & (s.N == 20)]
    num("nsBicTwentyEdgesMin", nsb.edges.min(), "{:.0f}")
    num("nsBicTwentyEdgesMax", nsb.edges.max(), "{:.0f}")
    cvo = s[(s.estimator == "glasso") & (s.tuning == "cv") & (s.N == 400)]
    tr = rd("a_truth.csv").groupby("network").true_edges.mean()
    num("cvOverMin", min(cvo[cvo.network == n].edges.min() / tr[n] for n in ("er", "hub")), "{:.1f}")
    num("cvOverMax", max(cvo[cvo.network == n].edges.max() / tr[n] for n in ("er", "hub")), "{:.1f}")
    num("glRefitFail", int(flags.set_index("N").loc[20, "glasso_refit_failed"]), "{:,d}")
    num("glFitsTwenty", int(flags.set_index("N").loc[20, "glasso_fits"]), "{:,d}")
    # C2 on simulations
    num("biasGlERFour", sel("er", "dominance", 400, "glasso_bic", "bias"), "{:+.2f}")
    num("biasRwERFour", sel("er", "dominance", 400, "reweighted_bic", "bias"), "{:+.3f}")
    num("biasGlERHundred", sel("er", "dominance", 100, "glasso_bic", "bias"), "{:+.2f}")
    num("biasRwERHundred", sel("er", "dominance", 100, "reweighted_bic", "bias"), "{:+.2f}")
    num("fOneGlCVERFour", sel("er", "dominance", 400, "glasso_cv", "f1"))
    num("fOneRwCVERFour", sel("er", "dominance", 400, "reweighted_cv", "f1"))
    num("fOneGlCVHubFour", sel("hub", "dominance", 400, "glasso_cv", "f1"))
    num("fOneRwCVHubFour", sel("hub", "dominance", 400, "reweighted_cv", "f1"))
    rw20 = s[(s.estimator == "reweighted") & (s.N == 20) & (s.eps == 1e-3)]
    num("rwBicTwentyEdgesMin", rw20[rw20.tuning == "bic"].edges.min(), "{:.0f}")
    num("rwBicTwentyEdgesMax", rw20[rw20.tuning == "bic"].edges.max(), "{:.0f}")
    num("rwBicTwentyHitMin", 100 * rw20[rw20.tuning == "bic"].hit_low.min(), "{:.0f}")
    num("rwBicTwentyHitMax", 100 * rw20[rw20.tuning == "bic"].hit_low.max(), "{:.0f}")
    num("rwCvTwentyEdgesMax", rw20[rw20.tuning == "cv"].edges.max(), "{:.1f}")
    rwd = s[(s.estimator == "reweighted") & (s.N >= 100)]
    gap = rwd.pivot_table(index=["network", "q_method", "N", "tuning"], columns="eps", values="f1")
    num("epsGapMax", (gap[1e-3] - gap[1e-2]).abs().max())
    fl = flags.set_index("N")
    num("rwFits", int(fl.rw_fits.sum()), "{:,d}")
    num("rwMMcap", int(fl.rw_mm_cap.sum()), "{:d}")
    num("rwBudget", int(fl.rw_budget.sum()), "{:d}")
    num("rwFinc", int(fl.rw_f_inc_rel.sum()), "{:d}")
    num("rwAdmmNonconv", int(fl.rw_admm_nonconv.sum()), "{:d}")
    num("glAdmmNonconv", int(fl.glasso_admm_nonconv.sum()), "{:d}")
    num("nDatasets", int(len(timing)), "{:d}")
    num("simMinutes", timing.total.sum() / 60 / 6, "{:.0f}")


def strength_numbers(st):
    """Share of true edges found at the path point with the true edge count, by |q_ij|."""
    t = st.groupby(["N", "bin"])[["found", "n_edges"]].sum()
    tpr = t.found / t.n_edges
    for N, nk in ((20, "Twenty"), (100, "Hundred"), (400, "Four")):
        for b, bk in (("below 0.1", "Weak"), ("0.1 to 0.2", "Mid"), ("0.2 and above", "Strong")):
            num(f"str{bk}{nk}", 100 * tpr.loc[(N, b)], "{:.0f}")


# ------------------------------------------------------------------ Part B
def sector_order(names):
    return [t for ts in SECTORS.values() for t in ts if t in names]


def fig_nifty(edges, names, lam_grid, choice):
    order = sector_order(names)
    pos = {t: k for k, t in enumerate(order)}
    p = len(order)
    M = np.full((p, p), np.nan)
    for r in edges.itertuples():
        a, b = sorted((pos[r.i], pos[r.j]))
        M[a, b] = r.freq_glasso
        M[b, a] = r.freq_ns
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1], ))
    im = ax1.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    k = 0
    ticks, labels = [], []
    for sec, ts in SECTORS.items():
        n = len(ts)
        if k:
            ax1.axhline(k - 0.5, color=MUTED, lw=0.3)
            ax1.axvline(k - 0.5, color=MUTED, lw=0.3)
        ticks.append(k + (n - 1) / 2)
        labels.append(SHORT.get(sec, sec))
        k += n
    ax1.set_xticks(ticks, labels, rotation=90, fontsize=5.5)
    ax1.set_yticks(ticks, labels, fontsize=5.5)
    ax1.tick_params(length=0)
    ax1.set_title("selection frequency over 50 half-samples\nupper: graphical lasso, lower: neighbourhood sel.", fontsize=7)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_linewidth(0.3)
    per = lam_grid.groupby(["estimator", "network", "q_method", "lam"]).f1.mean().reset_index()
    pooled = lam_grid.groupby(["estimator", "lam"]).f1.mean().reset_index()
    ch = choice[choice.scope == "pooled"].set_index("estimator")
    for est, col, lab in (("glasso", BLUE, "graphical lasso"), ("ns", ORANGE, "neighbourhood sel.")):
        for (_, _), sub in per[per.estimator == est].groupby(["network", "q_method"]):
            ax2.plot(sub.lam, sub.f1, color=col, lw=0.5, alpha=0.35)
        sub = pooled[pooled.estimator == est]
        ax2.plot(sub.lam, sub.f1, color=col, lw=1.4, label=lab)
    ax2.axvline(ch.loc["glasso", "lam"], color=MUTED, lw=0.6, ls=":")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"penalty $\lambda$ (data standardised)")
    ax2.set_ylabel("mean F1")
    ax2.set_title(f"choosing $\\lambda$: simulation at p = {macros["pStocks"]}, N = {macros["nDays"]}\n"
                  "thick: mean of four settings, thin: each setting", fontsize=7)
    ax2.set_ylim(0, 1)
    ax2.grid(color=GRID, lw=0.4)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left")
    fig.tight_layout(pad=0.3, w_pad=3.0)
    fig.savefig(os.path.join(OUT, "fig_nifty.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_nifty.pdf")


def tab_edges(edges):
    st = edges[edges.freq_glasso >= 0.8]
    rows = st.reindex(st.pcor_refit.abs().sort_values(ascending=False).index).head(4)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"pair & sectors & corr. & \multicolumn{3}{c}{selection freq.} & \multicolumn{2}{c}{partial corr.} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r" & & & lasso & NS & mkt.\ out & refit & lasso \\", r"\midrule"]
    for r in rows.itertuples():
        sec = r.sector_i if r.sector_i == r.sector_j else f"{r.sector_i}/{r.sector_j}"
        pair = f"{r.i}, {r.j}".replace("&", r"\&")
        lines.append(f"{pair} & {sec} & ${r.corr:.2f}$ & {r.freq_glasso:.2f} & {r.freq_ns:.2f} & {r.freq_glasso_market:.2f} & "
                     f"${r.pcor_refit:+.2f}$ & ${r.pcor_glasso:+.2f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_edges.tex", "\n".join(lines) + "\n")


def part_b_numbers(edges, summ, matched, mtruth, choice):
    sm = summ.iloc[0]
    num("nDays", int(sm.N), "{:d}")
    num("pStocks", int(sm.p), "{:d}")
    num("nHalf", int(sm.N) // 2, "{:d}")
    ch = choice[choice.scope == "pooled"].set_index("estimator")
    per = choice[choice.scope == "setting"]
    num("lamGl", ch.loc["glasso", "lam"], "{:.3f}")
    num("lamNs", ch.loc["ns", "lam"], "{:.3f}")
    num("lamIdx", int(ch.loc["glasso", "k"]) + 1, "{:d}")
    num("lamGridSize", int(ch.loc["glasso", "grid_size"]), "{:d}")
    num("lamSpreadMin", per.lam.min(), "{:.3f}")
    num("lamSpreadMax", per.lam.max(), "{:.3f}")
    num("lamFOneGl", ch.loc["glasso", "f1"])
    num("lamFOneNs", ch.loc["ns", "f1"])
    num("BFullGl", int(edges.glasso_full.astype(str).eq("True").sum()), "{:d}")
    num("BFullNs", int(edges.ns_full.astype(str).eq("True").sum()), "{:d}")
    g, n = edges.freq_glasso >= 0.8, edges.freq_ns >= 0.8
    gm = edges.freq_glasso_market >= 0.8
    num("stGl", int(g.sum()), "{:d}")
    num("stNs", int(n.sum()), "{:d}")
    num("stBoth", int((g & n).sum()), "{:d}")
    num("stJac", (g & n).sum() / (g | n).sum())
    num("stAlways", int((edges.freq_glasso == 1).sum()), "{:d}")
    num("pairs", len(edges), "{:,d}")
    num("withinGl", 100 * edges.same_sector[g].mean(), "{:.0f}")
    num("withinNs", 100 * edges.same_sector[n].mean(), "{:.0f}")
    num("withinBase", 100 * edges.same_sector.mean(), "{:.0f}")
    num("withinRatio", edges.same_sector[g].mean() / edges.same_sector.mean(), "{:.0f}")
    num("withinMkt", 100 * edges.same_sector[gm].mean(), "{:.0f}")
    num("stMkt", int(gm.sum()), "{:d}")
    num("stKeptMkt", int((g & gm).sum()), "{:d}")
    num("negStable", int((g & (edges.pcor_refit < 0)).sum()), "{:d}")
    R = pd.read_csv(os.path.join(HERE, "data", "nifty50_returns.csv"), index_col=0)
    ev = np.linalg.eigvalsh(np.corrcoef(R.values.T))
    num("topEig", 100 * ev[-1] / ev.sum(), "{:.0f}")
    num("excessKurtMedian", float(R.kurt().median()), "{:.1f}")
    num("strongestPcor", edges.pcor_refit.abs().max())
    mt = mtruth.iloc[0]
    num("mTrueEdges", int(mt.true_edges), "{:d}")
    num("mLmin", mt.lmin, "{:.3f}")
    num("mQmed", mt.q_median, "{:.3f}")
    num("mQmax", mt.q_max, "{:.2f}")
    m = matched.groupby("estimator").mean(numeric_only=True)
    for est, key in (("glasso", "Gl"), ("ns", "Ns")):
        num(f"mTpr{key}", m.loc[est, "tpr"])
        num(f"mFpr{key}", m.loc[est, "fpr"], "{:.3f}")
        num(f"mEdges{key}", m.loc[est, "edges"], "{:.0f}")
        num(f"mStTpr{key}", m.loc[est, "stable_tpr"])
        num(f"mStFpr{key}", m.loc[est, "stable_fpr"], "{:.3f}")
        num(f"mStPrec{key}", 100 * m.loc[est, "stable_precision"], "{:.0f}")
    num("mStrong", int(m.loc["glasso", "strong_edges"]), "{:d}")
    num("mRecStrongMin", 100 * matched.recall_strong.min(), "{:.0f}")
    num("mPrecAlways", 100 * matched[matched.estimator == "glasso"].precision_always.mean(), "{:.0f}")
    num("mPrecAlwaysMin", 100 * matched.precision_always.min(), "{:.0f}")
    num("mReps", int(matched.rep.nunique()), "{:d}")
    flags = int(sm.sub_glasso_admm_nonconv + sm.sub_ns_warnings + sm.sub_market_glasso_admm_nonconv + sm.sub_market_ns_warnings
                + (not bool(sm.glasso_admm_ok)) + sm.ns_warnings)
    num("bSolverFlags", flags, "{:d}")


# ------------------------------------------------------------------ Part C2, one setting
def tab_c2(c2):
    m = c2.groupby(["target_frac", "estimator"]).mean(numeric_only=True)
    lines = [r"\begin{tabular}{rrcccccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{graphical lasso} & \multicolumn{4}{c}{reweighted} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
             r"target & & edges & TP & F1 & bias & edges & TP & F1 & bias \\", r"\midrule"]
    for t in sorted(c2.target_frac.unique()):
        gl, rw = m.loc[(t, "glasso")], m.loc[(t, "reweighted")]
        lab = {0.5: r"$\frac12|E|$", 1.0: r"$|E|$", 1.5: r"$\frac32|E|$"}[t]
        lines.append(f"{lab} & {int(gl.target)} & {gl.edges:.1f} & {gl.tp:.1f} & {gl.f1:.2f} & ${gl.bias:+.3f}$ & "
                     f"{rw.edges:.1f} & {rw.tp:.1f} & {rw.f1:.2f} & ${rw.bias:+.3f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_c2.tex", "\n".join(lines) + "\n")
    one = m.xs(1.0, level="target_frac")
    num("cTrue", int(c2.true_edges.iloc[0]), "{:d}")
    num("cBiasGl", one.loc["glasso", "bias"], "{:+.3f}")
    num("cBiasRw", one.loc["reweighted", "bias"], "{:+.3f}")
    num("cBiasDetGl", one.loc["glasso", "bias_detected"], "{:+.3f}")
    num("cBiasDetRw", one.loc["reweighted", "bias_detected"], "{:+.3f}")
    num("cFOneGl", one.loc["glasso", "f1"])
    num("cFOneRw", one.loc["reweighted", "f1"])
    tp_gap = (m.xs("glasso", level="estimator").tp - m.xs("reweighted", level="estimator").tp).abs().max()
    num("cTpGapMax", tp_gap, "{:.1f}")
    num("cGapMax", int(c2.gap.abs().max()), "{:d}")
    rw = c2[c2.estimator == "reweighted"]
    num("cFits", len(rw), "{:d}")
    num("cFinc", int((pd.to_numeric(rw.n_inc_rel) > 0).sum()), "{:d}")
    num("cMMcap", int((rw.mm_converged.astype(str) != "True").sum()), "{:d}")
    num("cLamOverEps", float((rw.lam_over_lmax / 1e-3).median()))


# ------------------------------------------------------------------ aside and checks
def tab_lap(lap):
    s = lap[lap.data == "synthetic"]
    m = s.groupby(["N", "method", "par"])[["edges", "f1"]].mean()
    r = lap[lap.data == "nifty"].set_index(["method", "par"])
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{$\ell_1$, $\beta =$} & \multicolumn{4}{c}{log-sum, $\lambda =$} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"data & 0 & 0.1 & 1 & 10 & 0.01 & 0.03 & 0.1 & 0.3 \\", r"\midrule"]
    for N in (20, 100, 400):
        e = [m.loc[(N, "l1", b), "edges"] for b in (0.0, 0.1, 1.0, 10.0)] + [m.loc[(N, "logsum", l), "edges"] for l in (0.01, 0.03, 0.1, 0.3)]
        f = [m.loc[(N, "l1", b), "f1"] for b in (0.0, 0.1, 1.0, 10.0)] + [m.loc[(N, "logsum", l), "f1"] for l in (0.01, 0.03, 0.1, 0.3)]
        lines.append(f"synthetic, $N={N}$, edges & " + " & ".join(f"{v:.0f}" for v in e) + r" \\")
        lines.append(r"\quad F1 & " + " & ".join(f"{v:.2f}" for v in f) + r" \\")
    e = [r.loc[("l1", b), "edges"] for b in (0.0, 0.1, 1.0, 10.0)] + [r.loc[("logsum", l), "edges"] for l in (0.01, 0.03, 0.1, 0.3)]
    w = [r.loc[("l1", b), "within_sector"] for b in (0.0, 0.1, 1.0, 10.0)] + [r.loc[("logsum", l), "within_sector"] for l in (0.01, 0.03, 0.1, 0.3)]
    lines.append(r"\midrule NIFTY 50, edges & " + " & ".join(f"{v:.0f}" for v in e) + r" \\")
    lines.append(r"\quad within-sector share & " + " & ".join(f"{v:.2f}" for v in w) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_lap.tex", "\n".join(lines) + "\n")
    num("lapTrueEdges", s.true_edges.mean(), "{:.0f}")
    num("lapEdgesBetaZero", m.loc[(20, "l1", 0.0), "edges"], "{:.0f}")
    num("lapEdgesBetaTen", m.loc[(20, "l1", 10.0), "edges"], "{:.0f}")
    num("lapFOneLOne", m.loc[(400, "l1", 0.0), "f1"])
    num("lapFOneLogsum", max(m.loc[(400, "logsum", l), "f1"] for l in (0.01, 0.03, 0.1, 0.3)))
    num("lapNiftyZero", r.loc[("l1", 0.0), "edges"], "{:.0f}")
    num("lapNiftyTen", r.loc[("l1", 10.0), "edges"], "{:.0f}")
    num("lapNiftyLogsum", r.loc[("logsum", 0.1), "edges"], "{:.0f}")
    num("lapFails", int(lap.solves_failed.sum()), "{:d}")
    num("lapFinc", int(lap.f_inc_rel.sum()), "{:d}")
    num("lapMMcap", int((lap[lap.method == "logsum"].mm_converged.astype(str) == "False").sum()), "{:d}")
    num("lapMMfits", int((lap.method == "logsum").sum()), "{:d}")


def probe_numbers():
    """The N = 20 lines of grid_probe.log (see grid_probe.py)."""
    rows = []
    for line in open(os.path.join(RESULTS, "grid_probe.log")):
        if " N=20 " in line and " extra " in line:
            f = dict(kv.split("=", 1) for kv in line.split() if "=" in kv and not kv.startswith("N="))
            rows.append(dict(ratio=float(line.split("lam/eps=")[1].split()[0]), t=float(line.split("t=")[1].split("s")[0]),
                             budget=f["budget"] == "True", refit=f["refit_ok"] == "True"))
    d = pd.DataFrame(rows)
    hi, lo = d[d.ratio > 0.07], d[d.ratio < 0.07]
    num("probeSettings", len(hi), "{:d}")
    num("probeHiMax", hi.t.max(), "{:.0f}")
    num("probeLoMax", lo.t.max(), "{:.0f}")
    num("probeLoBudget", int(lo.budget.sum()), "{:d}")
    num("probeLoRefit", int(lo.refit.sum()), "{:d}")


def check_numbers(chk):
    num("skMaxDiff", chk.max_abs_diff.max(), "{:.0e}")
    num("skMismatch", int(chk.support_mismatch.sum()), "{:d}")
    num("skObjDiff", chk.objective_rel_diff.abs().max(), "{:.0e}")
    num("skEdgesMin", int(chk.edges_ours.min()), "{:d}")
    num("skEdgesMax", int(chk.edges_ours.max()), "{:d}")


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = rd("a_grid.csv")
    fig_roc(grid)
    tab_truth(rd("a_truth.csv"))
    s = rd("a_summary.csv")
    tab_f1(s)
    part_a_numbers(s, rd("a_paired.csv"), rd("a_errors.csv"), rd("a_flags.csv"), rd("a_timing.csv"), grid)
    strength_numbers(rd("a_strength.csv"))
    edges = rd("b_edges.csv")
    names = sorted(set(edges.i) | set(edges.j))
    part_b_numbers(edges, rd("b_summary.csv"), rd("b_matched.csv"), rd("b_matched_truth.csv"), rd("b_lambda_choice.csv"))
    fig_nifty(edges, names, rd("b_lambda.csv"), rd("b_lambda_choice.csv"))
    tab_edges(edges)
    tab_c2(rd("c2_matched.csv"))
    tab_lap(rd("lap_fits.csv"))
    check_numbers(rd("check_sklearn.csv"))
    probe_numbers()
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()))
    write("numbers.tex", "% generated by make_report_assets.py; do not edit\n" + body + "\n")


if __name__ == "__main__":
    main()
