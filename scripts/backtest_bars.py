"""Backtest on intraday bars collected by scripts/fetch_bars.py (one or more instruments).

What is real and what is assumed
--------------------------------
* Real: price paths (bar closes), hence the price-risk part of the shortfall, and
  realized volatility.
* Assumed: temporary impact (linear, coefficient --eta, as a fraction of price).
  Bars contain no fills, so impact cannot be measured; several values are reported.

Design
------
* Execution windows: non-overlapping 30 minutes starting 10:00, 10:30, ..., 15:30
  New York time, one step per bar (30 steps for 1m, 6 for 5m).
* Prices normalised by the arrival price (close of the bar before the window):
  P0 = 1, T = 1, as in the paper.
* Ex-ante volatility: realized variance over the --trail-min minutes (default 6 h)
  before each step, from all bars including the overnight session, rescaled to 30
  minutes.  Dividing by an estimated volatility itself fattens tails: with n returns
  in the estimate, Gaussian returns give roughly a t_n law with excess kurtosis
  6/(n-4).  This noise floor is reported as "exante_noise_floor"; a long window
  keeps it small.
* Per instrument, chronological split: the first half of the days estimates the
  long-run variance sigma_bar^2; strategies are evaluated on the second half.
* Strategies: TWAP; AC with sigma_bar; AC re-solved each step with ex-ante vol.

Proposition 4.1 test (impact-free)
-----------------------------------
S = -sum_k I_k (P_{k+1} - P_k) for the AC schedule.  We compare the excess kurtosis
of S / sigma_bar (instrument-normalised, "unconditional") with that of
S / sigma_exante (scaled by the volatility known at the start of the window).
The proposition predicts the first is positive and the second close to zero.

Usage:  python scripts/backtest_bars.py --interval 5m
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--interval", default="5m", choices=["1m", "5m"])
ap.add_argument("--root", default="data")
ap.add_argument("--symbols", nargs="*", default=None, help="default: every data/<SYM>_<interval> folder")
ap.add_argument("--eta", type=float, nargs="+", default=[2.5e-8, 2.5e-7, 2.5e-6])
ap.add_argument("--lam", type=float, default=0.05)
ap.add_argument("--Q", type=float, default=100.0)
ap.add_argument("--trail-min", type=int, default=360)
ap.add_argument("--window-min", type=int, default=30, help="execution window length (minutes); outputs get suffix _w<len> unless 30")
ap.add_argument("--out", default="results")
ap.add_argument("--fig", default="figures")
args = ap.parse_args()

MIN = int(args.interval[:-1])
WIN = args.window_min
N_STEP = WIN // MIN
SUFFIX = "" if WIN == 30 else f"_w{WIN}"
dt = 1.0 / N_STEP
TRAIL = args.trail_min // MIN
rng = np.random.default_rng(0)

dirs = sorted(glob.glob(os.path.join(args.root, f"*_{args.interval}")))
if args.symbols:
    dirs = [d for d in dirs if os.path.basename(d).split("_")[0] in args.symbols]
if not dirs:
    sys.exit(f"no data folders data/*_{args.interval}; run scripts/fetch_bars.py first")


def load(d):
    files = sorted(glob.glob(os.path.join(d, "*.csv.gz")))
    if not files:
        return None
    b = pd.concat([pd.read_csv(f, index_col=0) for f in files])
    b.index = pd.to_datetime(b.index, utc=True).tz_convert("America/New_York")
    return b[~b.index.duplicated()].sort_index()["Close"]


def windows_for(close):
    lr = np.log(close).diff()
    lr_t = lr.index.values
    lr_v = lr.to_numpy()
    out = []
    for day, g in close.groupby(close.index.date):
        grid = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq=f"{MIN}min", tz="America/New_York")
        c = g.reindex(grid)
        if c.isna().mean() > 0.05:
            continue
        c = c.ffill().bfill()
        for start in pd.date_range(f"{day} 10:00", pd.Timestamp(f"{day} 16:00") - pd.Timedelta(minutes=WIN), freq=f"{WIN}min", tz="America/New_York"):
            i0 = grid.get_loc(start)
            if i0 + N_STEP > len(grid):
                continue
            P = c.iloc[i0 - 1: i0 + N_STEP].to_numpy()
            P = P / P[0]
            trail = []
            for k in range(N_STEP):
                t_k = grid[i0 + k].to_datetime64()
                lo = np.searchsorted(lr_t, t_k - np.timedelta64(args.trail_min, "m"))
                hi = np.searchsorted(lr_t, t_k)
                r = lr_v[lo:hi]
                r = r[np.isfinite(r)]
                trail.append(np.sum(r ** 2) * WIN / args.trail_min if len(r) >= TRAIL // 2 else np.nan)
            out.append(dict(day=str(day), start=start.strftime("%H:%M"), P=P, trail=np.array(trail), rv=float(np.sum(np.diff(np.log(P)) ** 2))))
    return out


def frac(k, kappa):
    tau, tau_next = 1 - k * dt, 1 - (k + 1) * dt
    if tau_next <= 1e-12:
        return 1.0
    return 1 - np.sinh(kappa * tau_next) / np.sinh(kappa * tau)


def run(w, policy, eta, s2bar):
    I, cost, impact, Ip = args.Q, 0.0, 0.0, [args.Q]
    for k in range(N_STEP):
        if policy == "TWAP":
            a = 1.0 / (N_STEP - k)
        else:
            s2 = s2bar if policy == "AC" or not np.isfinite(w["trail"][k]) or w["trail"][k] <= 0 else w["trail"][k]
            a = frac(k, np.sqrt(args.lam * s2 / eta))
        x = I if k == N_STEP - 1 else a * I
        cost += x * (1.0 - w["P"][k] + eta * x / dt)
        impact += eta * x * x / dt
        I -= x
        Ip.append(I)
    return cost, impact, np.array(Ip)


def kurt_ci(x):
    x = np.asarray(x)
    b = [stats.kurtosis(rng.choice(x, len(x))) for _ in range(2000)]
    return [float(stats.kurtosis(x)), *[float(v) for v in np.percentile(b, [2.5, 97.5])]]


eta_mid = args.eta[len(args.eta) // 2]
summary = {"interval": args.interval, "steps_per_window": N_STEP, "trail_min": args.trail_min,
           "exante_noise_floor": 6.0 / max(TRAIL - 4, 1),
           "lam": args.lam, "Q": args.Q, "eta": args.eta, "instruments": {}}
rows = []
pool = {"S_uncond": [], "S_exante": [], "S_expost": [], "burst": [], "key": [], "diff": {str(e): {"TWAP": [], "AC-adaptive": []} for e in args.eta}}
for d in dirs:
    sym = os.path.basename(d).split("_")[0]
    close = load(d)
    if close is None:
        continue
    W = windows_for(close)
    days = sorted({w["day"] for w in W})
    if len(days) < 4:
        print(f"{sym}: only {len(days)} usable days, skipped")
        continue
    split = days[len(days) // 2]
    train = [w for w in W if w["day"] < split]
    test = [w for w in W if w["day"] >= split]
    s2bar = float(np.mean([w["rv"] for w in train]))
    info = {"n_days": len(days), "first_day": days[0], "last_day": days[-1], "n_windows": len(W),
            "n_test_windows": len(test), "sigma_bar": float(np.sqrt(s2bar)), "by_eta": {}}
    for eta in args.eta:
        res = {p: [run(w, p, eta, s2bar) for w in test] for p in ["TWAP", "AC", "AC-adaptive"]}
        e = {"kappaT_AC": float(np.sqrt(args.lam * s2bar / eta))}
        for p, r in res.items():
            c = np.array([x[0] for x in r]); imp = np.array([x[1] for x in r])
            e[p] = {"mean_IS_bps": float(c.mean() / args.Q * 1e4), "std_IS_bps": float(c.std(ddof=1) / args.Q * 1e4),
                    "mean_impact_bps": float(imp.mean() / args.Q * 1e4),
                    "objective": float(imp.mean() + args.lam * c.var(ddof=1))}
        for p in ["TWAP", "AC-adaptive"]:
            dd = (np.array([x[0] for x in res[p]]) - np.array([x[0] for x in res["AC"]])) / args.Q * 1e4
            pool["diff"][str(eta)][p].extend(dd.tolist())
            t, pv = stats.ttest_1samp(dd, 0.0)
            e[f"{p}_minus_AC_bps"] = {"mean": float(dd.mean()), "t": float(t), "p": float(pv)}
        info["by_eta"][str(eta)] = e
    Su, Se, Sp = [], [], []
    for w in W:
        if not np.isfinite(w["trail"][0]) or w["trail"][0] <= 0:
            continue
        _, _, Ip = run(w, "AC", eta_mid, s2bar)
        s = -np.sum(Ip[:-1] * np.diff(w["P"])) / args.Q
        Su.append(s / np.sqrt(s2bar))
        Se.append(s / np.sqrt(w["trail"][0]))
        Sp.append(s / np.sqrt(max(w["rv"], 1e-16)))
        pool["burst"].append(w["rv"] / w["trail"][0])
        pool["key"].append((sym, w["day"], w["start"]))
        r = np.diff(np.log(w["P"]))
        m = len(r)
        bv = (np.pi / 2) * np.sum(np.abs(r[1:]) * np.abs(r[:-1])) * m / max(m - 1, 1)
        mu43 = 0.8308609  # E|Z|^{4/3} = 2^{2/3} Gamma(7/6) / Gamma(1/2)
        tq = m * mu43 ** -3 * m / max(m - 2, 1) * np.sum((np.abs(r[2:]) * np.abs(r[1:-1]) * np.abs(r[:-2])) ** (4 / 3))
        rows.append(dict(sym=sym, day=str(w["day"]), start=w["start"], S=s, S_uncond=s / np.sqrt(s2bar),
                         S_exante=s / np.sqrt(w["trail"][0]), S_expost=s / np.sqrt(max(w["rv"], 1e-16)),
                         rv=w["rv"], exante=w["trail"][0], s2bar=s2bar, bv=bv, tq=tq, m=m))
    info["kurtosis_unconditional"] = kurt_ci(Su)
    info["kurtosis_exante"] = kurt_ci(Se)
    info["kurtosis_expost"] = kurt_ci(Sp)
    pool["S_uncond"].extend(Su)
    pool["S_exante"].extend(Se)
    pool["S_expost"].extend(Sp)
    summary["instruments"][sym] = info
    print(f"{sym}: {len(days)} days, {len(W)} windows, sigma_bar={np.sqrt(s2bar):.4f}, "
          f"kurt uncond {info['kurtosis_unconditional'][0]:.2f}, ex-ante {info['kurtosis_exante'][0]:.2f}")

if not summary["instruments"]:
    sys.exit("no instrument with enough data")
summary["pooled"] = {
    "n_windows": len(pool["S_uncond"]),
    "kurtosis_unconditional": kurt_ci(pool["S_uncond"]),
    "kurtosis_exante": kurt_ci(pool["S_exante"]),
    "kurtosis_expost": kurt_ci(pool["S_expost"]),
    "strategy_diff_bps": {},
}
# where do the tails come from?
Sx = np.asarray(pool["S_exante"]); q99 = np.quantile(np.abs(Sx), 0.99)
burst = np.asarray(pool["burst"])
top = np.argsort(-np.abs(Sx))[:20]
from collections import Counter
cnt = Counter((pool["key"][i][1], pool["key"][i][2]) for i in top)
summary["pooled"]["tail_diagnostics"] = {
    "share_fourth_moment_top1pct": float(np.sum(Sx[np.abs(Sx) >= q99] ** 4) / np.sum(Sx ** 4)),
    "kurtosis_exante_without_top1pct": float(stats.kurtosis(Sx[np.abs(Sx) < q99])),
    "median_rv_over_exante_top1pct": float(np.median(burst[np.abs(Sx) >= q99])),
    "max_rv_over_exante": float(burst.max()),
    "top20_windows_sharing_day_and_time_with_another_contract": int(sum(c for c in cnt.values() if c > 1)),
    "top5": [list(pool["key"][i]) + [float(Sx[i]), float(burst[i])] for i in top[:5]],
}
z = np.asarray(pool["S_uncond"]); z = z - z.mean(); g = rng.standard_normal(len(z)) * z.std()
def _cvar(x, a):
    qq = np.quantile(x, a); return x[x >= qq].mean()
summary["pooled"]["cvar_ratio_vs_gaussian"] = {str(a): float(_cvar(z, a) / _cvar(g, a)) for a in [0.95, 0.99, 0.995]}
for e, dd in pool["diff"].items():
    summary["pooled"]["strategy_diff_bps"][e] = {}
    for p, v in dd.items():
        v = np.array(v)
        t, pv = stats.ttest_1samp(v, 0.0)
        summary["pooled"]["strategy_diff_bps"][e][p] = {"mean": float(v.mean()), "t": float(t), "p": float(pv), "n": int(len(v))}

os.makedirs(args.out, exist_ok=True)
os.makedirs(args.fig, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(args.out, f"backtest_windows_{args.interval}{SUFFIX}.csv.gz"), index=False)
summary["window_min"] = WIN
with open(os.path.join(args.out, f"backtest_summary_{args.interval}{SUFFIX}.json"), "w") as f:
    json.dump(summary, f, indent=2)

syms = list(summary["instruments"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for x, lab, col in [(pool["S_uncond"], "scaled by long-run vol", "#c0392b"), (pool["S_exante"], "scaled by ex-ante vol", "#1f3b73")]:
    z = np.sort((np.asarray(x) - np.mean(x)) / np.std(x))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    ax[0].plot(q, z, ".", ms=2.5, color=col, label=f"{lab} (excess kurt {stats.kurtosis(x):.2f})")
ax[0].plot([-4, 4], [-4, 4], "k--", lw=1)
ax[0].set(xlabel="Normal quantiles", ylabel="Standardised quantiles",
          title=f"Price-risk part of AC shortfall, pooled ({summary['pooled']['n_windows']} windows, {args.interval} bars)")
ax[0].legend(fontsize=8)
xs = np.arange(len(syms))
for j, (key, lab, col) in enumerate([("kurtosis_unconditional", "long-run vol", "#c0392b"), ("kurtosis_exante", "ex-ante vol", "#1f3b73")]):
    v = np.array([summary["instruments"][s][key] for s in syms])
    ax[1].errorbar(xs + (j - 0.5) * 0.25, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=col, capsize=3, label=f"scaled by {lab}")
ax[1].axhline(0, color="grey", ls="--")
ax[1].set_xticks(xs)
ax[1].set_xticklabels(syms)
ax[1].set(ylabel="Excess kurtosis (95% bootstrap)", title="By instrument")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(args.fig, f"fig_backtest_{args.interval}{SUFFIX}.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(args.fig, f"fig_backtest_{args.interval}{SUFFIX}.pdf"), bbox_inches="tight")
print(json.dumps(summary["pooled"], indent=2))
