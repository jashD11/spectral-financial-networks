"""One-time fetch of NIFTY 50 daily log returns, 1 Jan 2022 to 31 Dec 2024.

Run from sc663/course:  python data/fetch_nifty.py
Writes data/nifty50_returns.csv (one column per stock, NSE symbols) and
data/nsei_returns.csv (the index, used only for the market sensitivity run), plus
data/fetch_log.txt. Skips if the returns file exists, so the frozen copy is what the
report uses. Prices are Yahoo Finance closes adjusted for splits and dividends.
"""
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nifty_tickers import INDEX, TICKERS, YAHOO_ALTERNATIVES  # noqa: E402

START, END = "2021-12-01", "2025-01-01"          # END is exclusive in yfinance
FIRST, LAST = "2022-01-01", "2024-12-31"
OUT = os.path.join(HERE, "nifty50_returns.csv")
OUT_INDEX = os.path.join(HERE, "nsei_returns.csv")
LOG = os.path.join(HERE, "fetch_log.txt")


def closes(symbol):
    px = yf.download(symbol, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    return px.dropna()


def log_returns(px):
    r = np.log(px / px.shift(1)).dropna()
    return r[(r.index >= FIRST) & (r.index <= LAST)]


def main():
    if os.path.exists(OUT):
        print(f"[skip] {OUT} exists; delete it to fetch again.")
        return
    lines, cols = [], {}
    for t in TICKERS:
        got = None
        for sym in YAHOO_ALTERNATIVES.get(t, [t + ".NS"]):
            px = closes(sym)
            if len(px) > 600:
                got = sym
                break
        if got is None:
            raise SystemExit(f"no usable price history for {t}")
        cols[t] = log_returns(px)
        lines.append(f"{t}: {got}, {len(px)} prices {px.index.min().date()} to {px.index.max().date()}")
    raw = pd.DataFrame(cols)
    lines.append(f"union of trading days: {len(raw)}; days with a missing stock: {int(raw.isna().any(axis=1).sum())}")
    R = raw.dropna()
    idx = log_returns(closes(INDEX)).reindex(R.index)
    lines.append(f"index {INDEX}: missing on {int(idx.isna().sum())} of the kept days")
    keep = idx.notna()
    R, idx = R[keep], idx[keep]
    lines.append(f"kept {len(R)} days x {R.shape[1]} stocks, {R.index.min().date()} to {R.index.max().date()}")
    R.to_csv(OUT, float_format="%.10g")
    idx.rename("NIFTY50").to_csv(OUT_INDEX, float_format="%.10g")
    with open(LOG, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
