"""Time one dataset per setting (seed 0) with the real job, then project the full run.

Run before any full simulation. Results are not kept as study output.
"""
import argparse
import os
import time

import numpy as np

import a_simulation as a
import generators as g
from common import pmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(a.PARTS, exist_ok=True)
    keys = [(n, m, N, 0) for n in g.NETWORKS for m in g.METHODS for N in a.NS]
    t0 = time.perf_counter()
    out = pmap(a.job, [(k, args.limit) for k in keys], args.workers)
    wall = time.perf_counter() - t0
    print(f"\nwall time for {len(keys)} datasets on {args.workers} workers: {wall:.1f}s\n")
    stages = ["glasso_full", "glasso_cv", "glasso_refit", "ns_full", "ns_cv", "rw_full", "rw_cv", "total"]
    print("network q_method N | " + " ".join(f"{s:>12s}" for s in stages))
    totals = []
    for d in out:
        tag = f"{d['key'][0]} {d['key'][1]} {d['key'][2]}"
        if d["abandoned"]:
            print(f"{tag} | ABANDONED at {d['limit']}s; finished stages {d['stages']}")
            totals.append(args.limit)
        else:
            print(f"{tag} | " + " ".join(f"{d['stages'].get(s, float('nan')):12.1f}" for s in stages))
            totals.append(d["stages"]["total"])
    n_full = len(a.all_keys())
    mean = float(np.mean(totals))
    print(f"\nmean per dataset {mean:.1f}s (abandoned counted at the limit); max {max(totals):.1f}s")
    print(f"projection for {n_full} datasets on {args.workers} workers: {mean * n_full / args.workers / 60:.0f} min")
    if any(d["abandoned"] for d in out):
        print("At least one dataset was abandoned, so this projection is a lower bound.")


if __name__ == "__main__":
    main()
