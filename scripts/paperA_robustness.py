"""Paper A, experiments A4-A6: where do the tails of execution risk come from?

A4  Horizon.  Excess kurtosis of the AC price-risk term for 15-, 30- and 60-minute
    windows (5m bars), against the Heston prediction (stationary V0, Prop. 4.1).
A5  Time of day.  Excess kurtosis by window start (30-minute windows, 5m bars),
    with bootstrap intervals; 10:00 New York is the release time of several
    scheduled US macro announcements.
A6  Jumps.  On 1-minute bars, bipower variation (Barndorff-Nielsen & Shephard 2004)
    splits realized variance into a continuous and a jump part; the ratio test of
    Huang & Tauchen (2005) flags windows with a jump.  Compound-Poisson jumps
    added to a Brownian price give, for a deterministic schedule I, excess kurtosis
        3 w^2 R / nu,   R = sum I^4 dt / (sum I^2 dt)^2,
    with w the jump share of variance and nu the expected number of jumps per
    window (Gaussian jump sizes).  We compare this prediction with the data.

Inputs: results/backtest_windows_*.csv.gz written by scripts/backtest_bars.py.
Usage:  python scripts/paperA_robustness.py
"""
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
from execdrl.model import HestonParams, ac_inventory, heston_excess_kurtosis_theory  # noqa: E402

rng = np.random.default_rng(0)
out = {"experiment_ids": ["A4", "A5", "A6"]}


def kci(x, B=2000):
    x = np.asarray(x)
    b = [stats.kurtosis(rng.choice(x, len(x))) for _ in range(B)]
    return [float(stats.kurtosis(x)), *map(float, np.percentile(b, [2.5, 97.5]))]


# ------------------------------------------------------------------ A4 horizon
hor = {}
for w, f in [(15, "results/backtest_windows_5m_w15.csv.gz"), (30, "results/backtest_windows_5m.csv.gz"),
             (60, "results/backtest_windows_5m_w60.csv.gz")]:
    d = pd.read_csv(f)
    hp = HestonParams()
    hp_h = HestonParams(**{**hp.__dict__, "horizon_years": hp.horizon_years * w / 30, "stationary_v0": True})
    n = 200
    tt = np.linspace(0, 1, n + 1)[:-1]
    I = ac_inventory(tt, 1.0, 1.5)              # representative kappa T at market volatility
    theory = float(heston_excess_kurtosis_theory(I ** 2 / n, hp_h))
    hp_f = HestonParams(**{**hp_h.__dict__, "stationary_v0": False})
    theory_fixed = float(heston_excess_kurtosis_theory(I ** 2 / n, hp_f))
    hor[w] = dict(n=len(d), long_run=kci(d.S_uncond), ex_ante=kci(d.S_exante), realized=kci(d.S_expost),
                  heston_stationary=theory, heston_fixed_v0=theory_fixed)
    print("A4", w, {k: (np.round(v, 2) if isinstance(v, list) else round(v, 4)) for k, v in hor[w].items() if k != "n"})
out["A4_horizon"] = hor
# rough volatility (RFSV, V0 fixed, comparable to ex-ante scaling): fit nu at 30 minutes, predict 15 and 60
from scipy.optimize import brentq  # noqa: E402
from execdrl.model import rfsv_excess_kurtosis_theory, HORIZON_YEARS  # noqa: E402
nr = 120
wr = ac_inventory(np.linspace(0, 1, nr + 1)[:-1], 1.0, 1.5) ** 2 / nr
rough = {}
for H in [0.05, 0.1, 0.2]:
    f = lambda nu, h: float(rfsv_excess_kurtosis_theory(wr, H, nu, HORIZON_YEARS * h / 30))
    nu = brentq(lambda v: f(v, 30) - hor[30]["ex_ante"][0], 0.01, 60)
    rough[str(H)] = dict(nu=float(nu), predicted={str(h): f(nu, h) for h in (15, 30, 60)})
out["A4_rough_fit"] = rough
print("A4 rough", rough)

# ------------------------------------------------------------------ A5 time of day
d = pd.read_csv("results/backtest_windows_5m.csv.gz")
tod = {}
for slot, g in d.groupby("start"):
    tod[slot] = dict(n=len(g), ex_ante=kci(g.S_exante, 1000), long_run=kci(g.S_uncond, 1000),
                     median_burst=float(np.median(g.rv / g.exante)))
out["A5_time_of_day"] = tod
for k, v in tod.items():
    print("A5", k, v["n"], np.round(v["ex_ante"], 2))

# ------------------------------------------------------------------ A6 jumps (1m bars)
d1 = pd.read_csv("results/backtest_windows_1m.csv.gz")
m = d1.m.to_numpy()
rv, bv, tq = d1.rv.to_numpy(), d1.bv.to_numpy(), d1.tq.to_numpy()
theta = np.pi ** 2 / 4 + np.pi - 5
z = ((rv - bv) / rv) / np.sqrt(theta / m * np.maximum(1.0, tq / bv ** 2))
flag = z > stats.norm.ppf(0.99)
w_share = float(np.sum(np.maximum(rv - bv, 0)[flag]) / np.sum(rv))      # jump variance in flagged windows
nu = float(flag.mean())                                                    # jumps per window (at most one counted)
tt = np.linspace(0, 1, 31)[:-1]
R = {}
for kT in [0.01, 1.0, 2.0]:
    I = ac_inventory(tt, 1.0, kT)
    R[str(kT)] = float(np.mean(I ** 4) / np.mean(I ** 2) ** 2)
pred = {k: 3 * w_share ** 2 * r / nu for k, r in R.items()}
emp = kci(d1.S_uncond)
emp_nojump = kci(d1.S_uncond[~flag])
out["A6_jumps"] = dict(n_windows=int(len(d1)), share_windows_with_jump=nu, jump_share_of_variance=w_share,
                       R_by_kappaT=R, predicted_excess_kurtosis=pred, empirical_excess_kurtosis=emp,
                       empirical_without_jump_windows=emp_nojump,
                       by_instrument={s: dict(share_windows_with_jump=float(flag[d1.sym == s].mean()),
                                              jump_share_of_variance=float(np.sum(np.maximum(rv - bv, 0)[(d1.sym == s) & flag]) / np.sum(rv[d1.sym == s])))
                                      for s in sorted(d1.sym.unique())})
print("A6", json.dumps({k: v for k, v in out["A6_jumps"].items() if k != "by_instrument"}, indent=1))

json.dump(out, open("results/paperA_robustness.json", "w"), indent=2)

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ws = sorted(hor)
for j, (key, lab, col) in enumerate([("long_run", "scaled by long-run vol", "#c0392b"), ("ex_ante", "scaled by ex-ante vol", "#1f3b73"),
                                     ("realized", "scaled by realized vol", "#1e8449")]):
    v = np.array([hor[w][key] for w in ws])
    ax[0].errorbar(np.array(ws) + (j - 1) * 2, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", capsize=3, color=col, label=lab)
ax[0].plot(ws, [hor[w]["heston_stationary"] for w in ws], "k--", label="Heston, stationary $V_0$")
ax[0].plot(ws, [hor[w]["heston_fixed_v0"] for w in ws], "k:", label="Heston, fixed $V_0$")
ax[0].plot(ws, [rough["0.05"]["predicted"][str(w)] for w in ws], "-.", color="#d68910", label="RFSV $H=0.05$, fitted at 30 min")
ax[0].axhline(0, color="grey", lw=0.6)
ax[0].set(xlabel="Window length (minutes)", ylabel="Excess kurtosis", title="A4: horizon", xticks=ws)
ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
slots = sorted(tod)
v = np.array([tod[s]["ex_ante"] for s in slots])
ax[1].errorbar(range(len(slots)), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", capsize=3, color="#1f3b73")
ax[1].set_xticks(range(len(slots)), slots, rotation=45)
ax[1].axhline(0, color="grey", lw=0.6)
ax[1].set(xlabel="Window start (New York)", ylabel="Excess kurtosis (ex-ante scaled)", title="A5: time of day, 30-min windows")
ax[2].hist(z, bins=60, color="#7f8c8d", density=True, alpha=0.8, label="Ratio statistic, 1-min bars")
xx = np.linspace(-4, 8, 200)
ax[2].plot(xx, stats.norm.pdf(xx), "k--", label="N(0,1) under no jumps")
ax[2].axvline(stats.norm.ppf(0.99), color="#c0392b", label=f"1% critical value ({100*nu:.0f}% flagged)")
ax[2].set(xlabel="Huang-Tauchen statistic", title="A6: jump test by window")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/fig_paperA_robustness.png", dpi=200, bbox_inches="tight")
fig.savefig("figures/fig_paperA_robustness.pdf", bbox_inches="tight")
