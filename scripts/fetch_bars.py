"""Download intraday bars from Yahoo Finance and store one gzipped CSV per day.

Yahoo limits: 1-minute bars ~30 days back (max 7 days per request),
5-minute bars ~60 days back.  Run daily (see .github/workflows/fetch-data.yml)
to build a longer history.  Files go to data/<SYMBOL>_<interval>/<date>.csv.gz,
e.g. data/ES_1m/2026-12-04.csv.gz.  A day is overwritten only if the new
download has more bars.

Usage:  python scripts/fetch_bars.py --tickers ES=F NQ=F --interval 5m --days 60
"""
import argparse
import os

import pandas as pd
import yfinance as yf

ap = argparse.ArgumentParser()
ap.add_argument("--tickers", nargs="+", default=["ES=F"])
ap.add_argument("--interval", default="1m", choices=["1m", "2m", "5m", "15m", "30m"])
ap.add_argument("--days", type=int, default=7)
ap.add_argument("--root", default="data")
args = ap.parse_args()

failed = []
for ticker in args.tickers:
    sym = ticker.replace("=F", "").replace("^", "").replace("=", "")
    out = os.path.join(args.root, f"{sym}_{args.interval}")
    os.makedirs(out, exist_ok=True)
    try:
        df = yf.download(ticker, period=f"{args.days}d", interval=args.interval, progress=False,
                         auto_adjust=False, prepost=True)
    except Exception as e:  # keep going for the other tickers
        print(f"{ticker}: download failed: {e}")
        failed.append(ticker)
        continue
    if df.empty:
        print(f"{ticker}: no data returned")
        failed.append(ticker)
        continue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df.index.name = "timestamp"
    written = 0
    for day, g in df.groupby(df.index.date):
        path = os.path.join(out, f"{day}.csv.gz")
        if os.path.exists(path) and len(pd.read_csv(path, index_col=0)) >= len(g):
            continue
        g.to_csv(path, compression="gzip")
        written += 1
    print(f"{ticker} {args.interval}: {len(df)} bars {df.index.min()} .. {df.index.max()}; wrote {written} files to {out}")

if len(failed) == len(args.tickers):
    raise SystemExit("all downloads failed")
