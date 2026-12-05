"""Download recent 1-minute bars and store one gzipped CSV per trading day.

yfinance serves 1-minute bars for roughly the last 30 days, in requests of at most
7 days.  Run daily (see .github/workflows/fetch-data.yml) to build a longer history.
Existing days are overwritten only if the new download has more bars.

Usage:  python scripts/fetch_bars.py [--ticker ES=F] [--days 7] [--out data/ES_1m]
"""
import argparse
import os
import sys

import pandas as pd
import yfinance as yf

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="ES=F")
ap.add_argument("--days", type=int, default=7)
ap.add_argument("--out", default="data/ES_1m")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

df = yf.download(args.ticker, period=f"{args.days}d", interval="1m", progress=False,
                 auto_adjust=False, prepost=True)
if df.empty:
    sys.exit(f"no data returned for {args.ticker}")
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
df.index.name = "timestamp"

written = 0
for day, g in df.groupby(df.index.date):
    path = os.path.join(args.out, f"{day}.csv.gz")
    if os.path.exists(path):
        old = pd.read_csv(path, index_col=0)
        if len(old) >= len(g):
            continue
    g.to_csv(path, compression="gzip")
    written += 1
print(f"{args.ticker}: {len(df)} bars, {df.index.min()} .. {df.index.max()}; wrote {written} day files to {args.out}")
