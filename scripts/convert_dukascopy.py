"""Convert dukascopy-node minute CSVs into the repository's daily bar files.

Input : CSV files with columns timestamp (ms, UTC), open, high, low, close[, volume].
Output: <root>/<SYM>_1m/<YYYY-MM-DD>.csv.gz and <root>/<SYM>_5m/... in New York time,
        columns Open, High, Low, Close, Volume (Dukascopy volume is quote/tick volume,
        not exchange volume: use it for nothing but filtering empty bars).

Usage:  python scripts/convert_dukascopy.py --sym ES --root dkdata raw/usa500idxusd-*.csv
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--sym", required=True)
ap.add_argument("--root", default="dkdata")
args = ap.parse_args()

frames = []
for f in args.files:
    if os.path.getsize(f) == 0:
        continue
    d = pd.read_csv(f)
    if d.empty:
        continue
    d.columns = [c.lower() for c in d.columns]
    ts = d["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):  # epoch: dukascopy-node writes ms; infer in case
        mag = float(ts.abs().median())
        unit = "s" if mag < 1e11 else "ms" if mag < 1e14 else "us" if mag < 1e17 else "ns"
        idx = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(ts, utc=True)
    d.index = pd.DatetimeIndex(idx).tz_convert("America/New_York")
    d = d.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    if "Volume" not in d:
        d["Volume"] = 0.0
    frames.append(d[["Open", "High", "Low", "Close", "Volume"]])
if not frames:
    raise SystemExit(f"{args.sym}: no data")
b = pd.concat(frames).sort_index()
b = b[~b.index.duplicated()]
b.index.name = "timestamp"
# Dukascopy fills closed-market minutes with flat zero-volume bars; drop them.
b = b[~((b["Volume"] == 0) & (b["High"] == b["Low"]))]
r5 = b.resample("5min", label="right", closed="right").agg(
    {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
n = 0
for iv, x in (("1m", b), ("5m", r5)):
    out = os.path.join(args.root, f"{args.sym}_{iv}")
    os.makedirs(out, exist_ok=True)
    for day, g in x.groupby(x.index.date):
        g.to_csv(os.path.join(out, f"{day}.csv.gz"), compression="gzip")
        n += 1
print(args.sym, len(b), "1m bars,", b.index.min(), "to", b.index.max(), ",", n, "day files")
