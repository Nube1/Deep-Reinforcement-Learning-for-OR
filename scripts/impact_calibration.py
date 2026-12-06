"""Execution backtest with impact calibrated to the square-root law.

Bars contain no fills, so impact cannot be *measured* here.  Instead of an
arbitrary linear coefficient, the cost of each child order follows the
empirical square-root law for metaorders (Almgren et al. 2005; Toth et al. 2011;
Bucci et al. 2019):

    cost per unit of a metaorder Q  ~  Y * sigma_D * sqrt(Q / V_D),

with every input except Y measured from the data of the instrument and day:
sigma_D = realized daily volatility (all 5m bars of the day), V_D = daily traded
volume, and the intraday volume profile.  Y in {0.5, 1} spans the published range.

Execution model (per unit of the order, prices normalised by the arrival price):
    step cost   x_k * c * sqrt( (x_k/dt) * (vbar / v_k) ),   c = Y sigma_D sqrt(Q/V_D)
so a TWAP in flat volume pays exactly the square-root law, and trading into a
thin bar costs more.  The order is Q = phi * (expected volume of the 30-min
window), phi in {1%, 5%, 10%}.

Information: c_hat, sigma_bar, the window volume forecast and the risk aversion
use only the first (estimation) half of each instrument's days; realized costs in
the second half use that day's realized sigma_D, V_D and bar volumes.

Strategies: TWAP; VWAP on the ex-ante (estimation-half) volume profile of the slot; AC with the linear-equivalent eta_eq = c_hat (the linear
coefficient that prices a TWAP like the square-root law); AC re-solved each step
with ex-ante volatility; the static optimum under power-3/2 cost
(execdrl.model.power_impact_optimum).  Risk aversion is set per instrument so that
kappa*T in {1, 3} at the calibrated eta_eq.

Usage:  python scripts/impact_calibration.py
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import power_impact_optimum  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--phi", type=float, nargs="+", default=[0.01, 0.05, 0.10])
ap.add_argument("--Y", type=float, nargs="+", default=[0.5, 1.0])
ap.add_argument("--kappaT", type=float, nargs="+", default=[1.0, 3.0])
ap.add_argument("--trail-min", type=int, default=360)
ap.add_argument("--out", default="results")
ap.add_argument("--fig", default="figures")
args = ap.parse_args()

MIN, N_STEP = 5, 6
dt = 1.0 / N_STEP
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.fig, exist_ok=True)


def load(d):
    files = sorted(glob.glob(os.path.join(d, "*.csv.gz")))
    b = pd.concat([pd.read_csv(f, index_col=0) for f in files])
    b.index = pd.to_datetime(b.index, utc=True).tz_convert("America/New_York")
    return b[~b.index.duplicated()].sort_index()[["Close", "Volume"]]


def windows(b):
    lr = np.log(b["Close"]).diff()
    lt, lv = lr.index.values, lr.to_numpy()
    day_rv = (lr ** 2).groupby(lr.index.date).sum()
    day_vol = b["Volume"].groupby(b.index.date).sum()
    out = []
    for day, g in b.groupby(b.index.date):
        if day_vol.get(day, 0) <= 0:
            continue
        grid = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq="5min", tz="America/New_York")
        c = g.reindex(grid)
        if c["Close"].isna().mean() > 0.05:
            continue
        c = c.ffill().bfill()
        for start in pd.date_range(f"{day} 10:00", f"{day} 15:30", freq="30min", tz="America/New_York"):
            i0 = grid.get_loc(start)
            if i0 + N_STEP > len(grid):
                continue
            P = c["Close"].iloc[i0 - 1: i0 + N_STEP].to_numpy()
            vol = c["Volume"].iloc[i0: i0 + N_STEP].to_numpy().astype(float)
            if vol.sum() <= 0:
                continue
            trail = []
            for k in range(N_STEP):
                tk = grid[i0 + k].to_datetime64()
                lo, hi = np.searchsorted(lt, tk - np.timedelta64(args.trail_min, "m")), np.searchsorted(lt, tk)
                r = lv[lo:hi]
                r = r[np.isfinite(r)]
                trail.append(np.sum(r ** 2) * 30.0 / args.trail_min if len(r) > 10 else np.nan)
            out.append(dict(day=day, slot=start.strftime("%H:%M"), P=P / P[0], vol=vol,
                            trail=np.array(trail), sigD=float(np.sqrt(day_rv[day])), VD=float(day_vol[day]),
                            rv=float(np.sum(np.diff(np.log(P)) ** 2))))
    return out


def ac_frac(k, kappa):
    tau, tn = 1 - k * dt, 1 - (k + 1) * dt
    if tn <= 1e-12:
        return 1.0
    if kappa < 1e-8:
        return 1.0 / (N_STEP - k)
    return 1 - np.sinh(kappa * tn) / np.sinh(kappa * tau)


def execute(w, sched, c_real):
    """sched: function (k, I, w) -> child order. Returns (total, impact, risk) per unit, in price fractions."""
    I, impact, risk = 1.0, 0.0, 0.0
    share = w["vol"] / w["vol"].mean()
    share = np.where(share > 0, share, 0.05)
    for k in range(N_STEP):
        x = I if k == N_STEP - 1 else min(max(sched(k, I, w), 0.0), I)
        impact += x * c_real * np.sqrt(x / dt / share[k])
        risk += x * (1.0 - w["P"][k])
        I -= x
    return impact + risk, impact, risk


summary, rows = {}, []
for d in sorted(glob.glob(os.path.join(args.root, "*_5m"))):
    sym = os.path.basename(d).split("_")[0]
    b = load(d)
    if b["Volume"].sum() <= 0:
        continue
    W = windows(b)
    days = sorted({w["day"] for w in W})
    if len(days) < 10:
        continue
    cut = days[len(days) // 2]
    est = [w for w in W if w["day"] < cut]
    test = [w for w in W if w["day"] >= cut]
    sig_bar = float(np.sqrt(np.mean([w["sigD"] ** 2 for w in est])))
    VD_bar = float(np.mean([w["VD"] for w in est]))
    Vslot = pd.Series({s: np.median([w["vol"].sum() for w in est if w["slot"] == s]) for s in {w["slot"] for w in est}})
    s2w = float(np.mean([w["rv"] for w in est]))
    # ex-ante intraday volume profile per slot (median bar share), for VWAP
    prof = {}
    for s_ in {w["slot"] for w in est}:
        sh = np.array([w["vol"] / w["vol"].sum() for w in est if w["slot"] == s_])
        pr = np.median(sh, axis=0)
        prof[s_] = pr / pr.sum()
    flat = np.full(N_STEP, 1.0 / N_STEP)
    summary[sym] = dict(days=len(days), test_windows=len(test), sigma_D_bps=1e4 * sig_bar, V_D=VD_bar,
                        window_share_of_day=float(Vslot.median() / VD_bar), configs={})
    for Y in args.Y:
        for phi in args.phi:
            for kT in args.kappaT:
                res = {s: [] for s in ["TWAP", "VWAP", "AC_linear", "AC_adaptive", "Power_opt"]}
                imp = {s: [] for s in res}
                c_hats = []
                for w in test:
                    Q_over_VD = phi * Vslot.get(w["slot"], Vslot.median()) / VD_bar     # ex-ante order size
                    c_hat = Y * sig_bar * np.sqrt(Q_over_VD)
                    c_real = Y * w["sigD"] * np.sqrt(phi * Vslot.get(w["slot"], Vslot.median()) / w["VD"])
                    c_hats.append(c_hat)
                    lam = kT ** 2 * c_hat / s2w                                       # kappa_bar T = kT
                    kap = np.sqrt(lam * s2w / c_hat)
                    _, Ipow = power_impact_optimum(1.0, c_hat, 1.5, lam, np.sqrt(s2w), n=N_STEP)
                    xpow = -np.diff(Ipow)
                    sch = {
                        "TWAP": lambda k, I, w: I / (N_STEP - k),
                        "VWAP": lambda k, I, w, pr=prof.get(w["slot"], flat): pr[k],
                        "AC_linear": lambda k, I, w, kap=kap: ac_frac(k, kap) * I,
                        "AC_adaptive": lambda k, I, w, lam=lam, c=c_hat: ac_frac(
                            k, np.sqrt(lam * (w["trail"][k] if np.isfinite(w["trail"][k]) else s2w) / c)) * I,
                        "Power_opt": lambda k, I, w, xp=xpow: xp[k],
                    }
                    for s, f in sch.items():
                        tot, im, _ = execute(w, f, c_real)
                        res[s].append(tot)
                        imp[s].append(im)
                    lam_used = lam
                base = np.array(res["TWAP"])
                cfg = dict(c_hat_bps=1e4 * float(np.median(c_hats)), lam=float(lam_used), strategies={})
                for s in res:
                    x = np.array(res[s])
                    obj = x.mean() + lam_used * x.var()
                    obj0 = base.mean() + lam_used * base.var()
                    dm = x - base
                    cfg["strategies"][s] = dict(mean_bps=1e4 * x.mean(), sd_bps=1e4 * x.std(), impact_bps=1e4 * np.mean(imp[s]),
                                                objective_vs_twap_pct=100 * (obj / obj0 - 1),
                                                mean_diff_bps=1e4 * dm.mean(), mean_diff_se_bps=1e4 * dm.std(ddof=1) / np.sqrt(len(dm)))
                    rows.append(dict(sym=sym, Y=Y, phi=phi, kT=kT, strategy=s, **cfg["strategies"][s], c_hat_bps=cfg["c_hat_bps"]))
                summary[sym]["configs"][f"Y={Y},phi={phi},kT={kT}"] = cfg
    print(sym, {k: round(v, 3) if isinstance(v, float) else v for k, v in summary[sym].items() if k != "configs"})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "impact_calibration.csv"), index=False)
# pooled across instruments (equal weight): objective change vs TWAP
pooled = df.groupby(["Y", "phi", "kT", "strategy"])[["objective_vs_twap_pct", "impact_bps", "c_hat_bps"]].mean().reset_index()
summary["_pooled"] = pooled.to_dict(orient="records")
summary["_paper_linear_twap_cost_bps"] = 1e4 * 2.5e-7 * 100  # eta*Q in the paper's normalised units
with open(os.path.join(args.out, "impact_calibration.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)

# figure: calibrated TWAP impact cost by instrument and participation; strategy comparison
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
syms = [s for s in summary if not s.startswith("_")]
for j, phi in enumerate(args.phi):
    vals = [summary[s]["configs"][f"Y={args.Y[-1]},phi={phi},kT={args.kappaT[0]}"]["c_hat_bps"] for s in syms]
    ax[0].bar(np.arange(len(syms)) + (j - 1) * 0.27, vals, 0.27, label=f"$\\phi$={phi:.0%}")
ax[0].axhline(summary["_paper_linear_twap_cost_bps"], color="k", ls="--", lw=1, label="Linear $\\eta Q$ assumed in Sec. 6")
ax[0].set_xticks(range(len(syms)), syms)
ax[0].set(ylabel="TWAP impact cost (bps)", title=f"Square-root law, Y={args.Y[-1]}: calibrated cost")
ax[0].legend(fontsize=8)
sub = pooled[(pooled.Y == args.Y[-1]) & (pooled.strategy != "TWAP")]
for s, mk in zip(["VWAP", "AC_linear", "AC_adaptive", "Power_opt"], "^osd"):
    for kT, ls in zip(args.kappaT, ["-", "--"]):
        q = sub[(sub.strategy == s) & (sub.kT == kT)]
        ax[1].plot(100 * q.phi, q.objective_vs_twap_pct, marker=mk, ls=ls, label=f"{s}, $\\kappa T$={kT:g}")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="Participation $\\phi$ (% of window volume)", ylabel="Objective vs TWAP (%)",
          title="Out-of-sample, pooled over instruments")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(args.fig, "fig_impact_calibration.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(args.fig, "fig_impact_calibration.pdf"), bbox_inches="tight")
print(pooled.round(3).to_string())
