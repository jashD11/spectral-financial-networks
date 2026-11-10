"""NIFTY 50 constituents on 31 December 2024 (after the 30 September 2024 rebalance,
which added Trent and Bharat Electronics and removed Divi's Laboratories and
LTIMindtree), with a broad sector label for each. Stocks that left the index during
2022 to 2024 (HDFC Ltd, UPL, Divi's Laboratories, LTIMindtree) are not included, so
the panel has survivorship bias, which the report states.
"""
SECTORS = {
    "Financials": ["AXISBANK", "BAJFINANCE", "BAJAJFINSV", "HDFCBANK", "HDFCLIFE", "ICICIBANK", "INDUSINDBK",
                   "KOTAKBANK", "SBILIFE", "SBIN", "SHRIRAMFIN"],
    "IT": ["HCLTECH", "INFY", "TCS", "TECHM", "WIPRO"],
    "Energy": ["BPCL", "COALINDIA", "ONGC", "RELIANCE"],
    "FMCG": ["BRITANNIA", "HINDUNILVR", "ITC", "NESTLEIND", "TATACONSUM"],
    "Auto": ["BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "M&M", "MARUTI", "TATAMOTORS"],
    "Metals": ["ADANIENT", "HINDALCO", "JSWSTEEL", "TATASTEEL"],
    "Pharma": ["APOLLOHOSP", "CIPLA", "DRREDDY", "SUNPHARMA"],
    "Power": ["NTPC", "POWERGRID"],
    "Materials": ["GRASIM", "ULTRACEMCO"],
    "Consumer": ["ASIANPAINT", "TITAN", "TRENT"],
    "Industrials": ["LT", "BEL", "ADANIPORTS"],
    "Telecom": ["BHARTIARTL"],
}
SECTOR_OF = {t: s for s, ts in SECTORS.items() for t in ts}
TICKERS = [t for ts in SECTORS.values() for t in ts]
assert len(TICKERS) == 50 and len(set(TICKERS)) == 50

# Yahoo symbols that differ from the NSE symbol + ".NS" are tried in order.
YAHOO_ALTERNATIVES = {"TATAMOTORS": ["TATAMOTORS.NS", "TMPV.NS"]}
INDEX = "^NSEI"
