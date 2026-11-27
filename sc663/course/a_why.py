"""Why the winner between glasso and NS depends on the network. Two checks.

1. Paired differences over seeds (same data for both estimators), from a_grid.csv:
   best F1 on the path (no tuning rule) and F1 at the BIC choice.
2. Where the errors are, refitting each dataset's paths: at the path point whose edge
   count is closest to the true count, the share of false positives that join two
   nodes with a common true neighbour ("two-hop" pairs), and TPR.
3. Edge strength: at the same path point, the share of true edges found, by |q_ij| on
   the unit-diagonal scale (bins STRENGTH_BINS).

Writes a_paired.csv, a_errors.csv and a_strength.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

import a_simulation as a
import estimators as es
import generators as g
from common import RESULTS, edges_of, pmap, write_csv

SETTING = ["network", "q_method", "N"]
STRENGTH_BINS = (0.0, 0.1, 0.2, np.inf)
BIN_NAMES = ("below 0.1", "0.1 to 0.2", "0.2 and above")


def paired():
    d = pd.read_csv(os.path.join(RESULTS, "a_grid.csv"))
    d = d[d.estimator.isin(["glasso", "ns"])]
    best = d.groupby(SETTING + ["seed", "estimator"]).f1.max().unstack()
    bic = d[d.selected_bic.astype(str) == "True"].set_index(SETTING + ["seed", "estimator"]).f1.unstack()
    rows = []
    for name, t in (("best_on_path", best), ("bic", bic)):
        diff = (t["glasso"] - t["ns"]).groupby(level=SETTING)
        s = diff.agg(["mean", "std", "count"])
        s["se"] = s["std"] / np.sqrt(s["count"])
        s["glasso_wins"] = diff.apply(lambda x: int((x > 0).sum()))
        s["ns_wins"] = diff.apply(lambda x: int((x < 0).sum()))
        s["measure"] = name
        rows.append(s.reset_index())
    return pd.concat(rows, ignore_index=True).rename(columns={"mean": "glasso_minus_ns"})


def classify(A_hat, A0, iu):
    est, true = A_hat[iu], A0[iu]
    two_hop = ((A0.astype(int) @ A0.astype(int)) > 0)[iu] & ~true
    fp = est & ~true
    return dict(edges=int(est.sum()), tpr=float((est & true).sum() / true.sum()), fp=int(fp.sum()),
                fp_two_hop_share=float((fp & two_hop).sum() / fp.sum()) if fp.any() else float("nan"),
                two_hop_pairs_share=float(two_hop.sum() / (~true).sum()))


def job(key):
    net, method, N, seed = key
    A0, Q0, _ = g.matched_precision(net, method, a.Q_SEED, a.P)
    X, S = g.sample(Q0, N, seed)
    iu = edges_of(a.P)
    k0 = int(A0[iu].sum())
    path = es.glasso_path(S, np.array(es.FRACS) * es.lambda_max(S))
    gl = [es.adjacency(e["Q"]) for e in path]
    Z = es.standardize(X)
    B, _ = es.ns_path(Z, np.array(es.FRACS) * es.ns_alpha_max(Z))
    ns = [es.or_rule(b) for b in B]
    rows, strength = [], []
    qabs = np.abs(Q0[iu])
    bins = np.digitize(qabs, STRENGTH_BINS[1:-1])
    for name, adjs in (("glasso", gl), ("ns", ns)):
        i = int(np.argmin([abs(int(A[iu].sum()) - k0) for A in adjs]))
        r = dict(network=net, q_method=method, N=N, seed=seed, estimator=name, true_edges=k0)
        r.update(classify(adjs[i], A0, iu))
        rows.append(r)
        found = adjs[i][iu]
        for b, label in enumerate(BIN_NAMES):
            on = A0[iu] & (bins == b)
            strength.append(dict(network=net, q_method=method, N=N, seed=seed, estimator=name, bin=label,
                                 n_edges=int(on.sum()), found=int((found & on).sum())))
    return rows, strength


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    p = paired()
    write_csv("a_paired.csv", p.to_dict("records"))
    outs = pmap(job, a.all_keys(), args.workers)
    rows = [r for out in outs for r in out[0]]
    write_csv("a_errors.csv", rows)
    write_csv("a_strength.csv", [r for out in outs for r in out[1]])
    e = pd.DataFrame(rows).groupby(SETTING + ["estimator"])[["edges", "tpr", "fp", "fp_two_hop_share", "two_hop_pairs_share"]].mean()
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.3f}")
    print("PAIRED F1 DIFFERENCES, glasso minus NS\n", p.to_string(index=False), "\n")
    print("ERRORS AT THE PATH POINT WITH EDGE COUNT CLOSEST TO THE TRUTH\n", e.to_string())


if __name__ == "__main__":
    main()
