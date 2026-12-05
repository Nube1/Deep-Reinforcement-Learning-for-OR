"""Backtest on 1-minute bars collected by scripts/fetch_bars.py.

What is real and what is assumed
--------------------------------
* Real: the price paths (bar closes) and therefore the price-risk part of the
  implementation shortfall, and realized volatility.
* Assumed: temporary impact (linear, coefficient --eta).  Bars contain no fills, so
  impact cannot be measured from them; results are reported for several values.

Design
------
* Regular trading hours 09:30-16:00 New York time.  Non-overlapping 30-minute
  windows starting 10:00, 10:30, ..., 15:30 (the first 30 minutes of each day are
  used only to initialise trailing volatility).  One step per minute (n = 30).
* Prices are normalised by the arrival price (close of the bar before the window),
  so P0 = 1 and time is in units of the window (T = 1), as in the paper.
* Chronological split: the first half of the days estimates the long-run
  volatility sigma_bar; strategies are evaluated on the second half only.
* Strategies: TWAP; AC with sigma_bar; AC re-solved each minute with trailing
  30-minute realized volatility (adaptive).  Sell Q = 100 contracts.

Proposition 4.1 test (no impact assumption needed)
---------------------------------------------------
For the AC schedule, S = -sum_k I_k (P_{k+1}-P_k) is the price-risk part of the
shortfall.  If fat tails come from variation in the volatility level across
windows, S has positive excess kurtosis, while S divided by the trailing 30-minute
realized volatility known at the start of the window (ex-ante) is close to Gaussian.
We report both, with bootstrap intervals.

Usage:  python scripts/backtest_bars.py [--data data/ES_1m] [--eta 2.5e-7 --lam 0.05]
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ES_1m")
ap.add_argument("--eta", type=float, nargs="+", default=[2.5e-8, 2.5e-7, 2.5e-6])
ap.add_argument("--lam", type=float, default=0.05)
ap.add_argument("--Q", type=float, default=100.0)
ap.add_argument("--min-days", type=int, default=20)
ap.add_argument("--out", default="results")
ap.add_argument("--fig", default="figures")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.data, "*.csv.gz")))
if not files:
    sys.exit(f"no data in {args.data}; run scripts/fetch_bars.py first")
bars = pd.concat([pd.read_csv(f, index_col=0) for f in files])
bars.index = pd.to_datetime(bars.index, utc=True).tz_convert("America/New_York")
bars = bars[~bars.index.duplicated()].sort_index()
bars = bars.between_time("09:30", "15:59")

N_STEP = 30
windows = []  # dict(day, start, P (31,), trail_rv (30,), rv)
for day, g in bars.groupby(bars.index.date):
    c = g["Close"]
    c = c[~c.index.duplicated()]
    full = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq="1min", tz="America/New_York")
    c = c.reindex(full)
    if c.isna().mean() > 0.05:
        continue
    c = c.ffill().bfill()
    lr = np.log(c).diff()
    for start in pd.date_range(f"{day} 10:00", f"{day} 15:30", freq="30min", tz="America/New_York"):
        i0 = c.index.get_loc(start)
        if i0 + N_STEP > len(c):
            continue
        P = c.iloc[i0 - 1: i0 + N_STEP].to_numpy()          # arrival = close of previous bar
        P = P / P[0]
        # trailing realized variance per window (scaled to the 30-minute horizon), known at each step
        trail = np.array([np.nansum(lr.iloc[i0 + k - N_STEP: i0 + k].to_numpy() ** 2) for k in range(N_STEP)])
        rv = float(np.sum(np.diff(np.log(P)) ** 2))
        windows.append(dict(day=str(day), start=str(start), P=P, trail=trail, rv=rv))

days = sorted({w["day"] for w in windows})
if len(days) < args.min_days:
    print(f"warning: only {len(days)} days of data; results will be noisy (target >= {args.min_days})")
split_day = days[len(days) // 2]
train = [w for w in windows if w["day"] < split_day]
test = [w for w in windows if w["day"] >= split_day]
sigma_bar2 = float(np.mean([w["rv"] for w in train]))  # long-run variance per horizon
dt = 1.0 / N_STEP


def schedule_fraction(k, kappa):
    tau, tau_next = 1 - k * dt, 1 - (k + 1) * dt
    if tau_next <= 1e-12:
        return 1.0
    if kappa < 1e-10:
        return 1.0 / (N_STEP - k)
    return 1 - np.sinh(kappa * tau_next) / np.sinh(kappa * tau)


def run(w, policy, eta, lam):
    I, cost, impact = args.Q, 0.0, 0.0
    Ipath = [I]
    for k in range(N_STEP):
        if policy == "TWAP":
            a = 1.0 / (N_STEP - k)
        elif policy == "AC":
            a = schedule_fraction(k, np.sqrt(lam * sigma_bar2 / eta))
        elif policy == "AC-adaptive":
            s2 = w["trail"][k] if w["trail"][k] > 0 else sigma_bar2
            a = schedule_fraction(k, np.sqrt(lam * s2 / eta))
        a = 1.0 if k == N_STEP - 1 else a
        x = a * I
        cost += x * (1.0 - w["P"][k] + eta * x / dt)   # sell at P_k minus temporary impact
        impact += eta * x * x / dt
        I -= x
        Ipath.append(I)
    return cost, np.array(Ipath), impact


summary = {"n_days": len(days), "first_day": days[0], "last_day": days[-1], "split_day": split_day,
           "n_train_windows": len(train), "n_test_windows": len(test),
           "sigma_bar_per_horizon": float(np.sqrt(sigma_bar2)), "lam": args.lam, "Q": args.Q, "by_eta": {}}

for eta in args.eta:
    res, imp = {}, {}
    for pol in ["TWAP", "AC", "AC-adaptive"]:
        r = [run(w, pol, eta, args.lam) for w in test]
        res[pol] = np.array([x[0] for x in r])
        imp[pol] = np.array([x[2] for x in r])
    out = {"kappaT_AC": float(np.sqrt(args.lam * sigma_bar2 / eta))}
    for pol, c in res.items():
        is_bps = c / args.Q * 1e4
        out[pol] = {"mean_IS_bps": float(is_bps.mean()), "std_IS_bps": float(is_bps.std(ddof=1)),
                    "mean_impact_cost_bps": float(imp[pol].mean() / args.Q * 1e4),
                    # E[impact] + lam Var[C]: the expected price move is zero, so its noisy sample mean is left out
                    "mean_var_objective": float(imp[pol].mean() + args.lam * c.var(ddof=1))}
    for pol in ["TWAP", "AC-adaptive"]:
        d = (res[pol] - res["AC"]) / args.Q * 1e4
        t, p = stats.ttest_1samp(d, 0.0) if len(d) > 2 else (np.nan, np.nan)
        out[f"{pol}_minus_AC_IS_bps"] = {"mean": float(d.mean()), "t": float(t), "p": float(p)}
    summary["by_eta"][str(eta)] = out

# ---- Proposition 4.1 test: price-risk part of the AC shortfall (impact-free) -------------
eta0 = args.eta[len(args.eta) // 2]
kap = np.sqrt(args.lam * sigma_bar2 / eta0)
S, S_scaled, S_exante = [], [], []
for w in windows:
    _, Ip, _ = run(w, "AC", eta0, args.lam)
    s = -np.sum(Ip[:-1] * np.diff(w["P"])) / args.Q * 1e4
    S.append(s)
    S_scaled.append(s / np.sqrt(max(w["rv"], 1e-16)))
    S_exante.append(s / np.sqrt(max(w["trail"][0], 1e-16)))
rng = np.random.default_rng(0)


def kurt_ci(x):
    x = np.asarray(x)
    b = [stats.kurtosis(rng.choice(x, len(x))) for _ in range(2000)]
    return [float(stats.kurtosis(x)), *[float(v) for v in np.percentile(b, [2.5, 97.5])]]


summary["prop41_test"] = {
    "n_windows": len(S),
    "excess_kurtosis_raw": kurt_ci(S),
    "excess_kurtosis_scaled_by_window_realized_vol": kurt_ci(S_scaled),
    "excess_kurtosis_scaled_by_trailing_vol": kurt_ci(S_exante),
    "note": "Prediction: raw > 0; scaled by trailing (ex-ante) volatility close to 0. Scaling by the window's own realized volatility is reported for reference; self-normalisation biases it below 0 even for Gaussian returns.",
}

os.makedirs(args.out, exist_ok=True)
os.makedirs(args.fig, exist_ok=True)
with open(os.path.join(args.out, "backtest_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for x, lab, col in [(S, "raw", "#c0392b"), (S_exante, "scaled by trailing (ex-ante) vol", "#1f3b73")]:
    z = np.sort((np.asarray(x) - np.mean(x)) / np.std(x))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    ax[0].plot(q, z, ".", ms=3, color=col, label=f"{lab} (excess kurt {stats.kurtosis(x):.2f})")
ax[0].plot([-4, 4], [-4, 4], "k--", lw=1)
ax[0].set(xlabel="Normal quantiles", ylabel="Standardised quantiles", title="Price-risk part of AC shortfall, ES 30-min windows")
ax[0].legend(fontsize=8)
etas = [float(e) for e in args.eta]
for pol, col in [("TWAP", "#7f8c8d"), ("AC", "#1f3b73"), ("AC-adaptive", "#1e8449")]:
    ax[1].plot(etas, [summary["by_eta"][str(e)][pol]["mean_var_objective"] for e in args.eta], "o-", color=col, label=pol)
ax[1].set(xscale="log", yscale="log", xlabel=r"assumed impact $\eta$", ylabel=r"$E[C]+\lambda\,\mathrm{Var}[C]$ (test windows)",
          title="Out-of-sample objective vs assumed impact")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(args.fig, "fig_backtest_bars.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(args.fig, "fig_backtest_bars.pdf"), bbox_inches="tight")
print(json.dumps(summary, indent=2))
