"""Paper A, experiments A8-A9: two checks on the source of the tails.

A8  Heston parameters estimated from the data.  Moments of the daily mean of the
    30-minute realized variances (contract mean = 1): dispersion and lag-one
    autocorrelation, corrected for sampling error (Var = 2/n for Gaussian returns)
    and for averaging a mean-reverting variance over the trading day.  Two clocks:
    variance evolves in trading time only, or in calendar time.  The fitted model
    is simulated (exact CIR transitions, rho = 0) and put through the same three
    scalings as the data, including the 6-hour ex-ante estimate.  Crude oil is
    left out of the pooled long fit: April 2020 dominates its moments.

A9  Scheduled announcements.  Windows are flagged from a calendar known in advance:
      * FOMC policy statement (14:00 New York) and press conference (14:30) on the
        scheduled meeting days in calendars/fomc_scheduled_meetings.csv;
      * FOMC minutes (14:00), released three weeks after each statement;
      * for crude oil, the weekly petroleum status report (Wednesdays, 10:30).
    Holiday shifts of the minutes and of the petroleum report are ignored.
    We report how much of the fourth moment of the ex-ante-scaled price-risk term
    the flagged windows carry, the excess kurtosis without them, and a
    calendar-aware scaling: the variance multiplier of each event type is estimated
    on the first half of the sample and applied to the second half.

Inputs: results/backtest_windows_5m.csv.gz and results/long/backtest_windows_5m.csv.gz
        (written by scripts/backtest_bars.py), calendars/fomc_scheduled_meetings.csv.
Usage:  python scripts/paperA_identification.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import ac_inventory  # noqa: E402

rng = np.random.default_rng(0)
SAMPLES = {"short": "results/backtest_windows_5m.csv.gz", "long": "results/long/backtest_windows_5m.csv.gz"}
out = {"experiment_ids": ["A8", "A9"]}


def kci(x, B=1000):
    x = np.asarray(x)
    b = [stats.kurtosis(rng.choice(x, len(x))) for _ in range(B)]
    return [float(stats.kurtosis(x)), *map(float, np.percentile(b, [2.5, 97.5]))]


# ------------------------------------------------------------------ A8 Heston estimated from the data
CLOCKS = {"trading": dict(L=1.0, gap=0.0, steps=78), "calendar": dict(L=0.25, gap=0.75, steps=288)}


def block_var(x):
    """Variance of the average of an OU-type process over a block, relative to Var(V); x = kappa * length."""
    return 2 * (x - 1 + np.exp(-x)) / x ** 2


def day_table(d):
    """Daily mean realized variance per contract (contract mean 1) with its next-day value."""
    p = d.groupby(["sym", "day"]).agg(v=("rv", "mean"), k=("rv", "size"), m=("m", "first")).reset_index()
    p = p[p.k == p.k.max()].copy()
    days = sorted(d.day.unique())
    p["nd"] = p.day.map(dict(zip(days[:-1], days[1:])))
    q = p.merge(p[["sym", "day", "v"]].rename(columns={"v": "v_n"}), left_on=["sym", "nd"], right_on=["sym", "day"], how="left", suffixes=("", "_n"))
    return q, 2.0 / (p.k.iloc[0] * p.m.iloc[0])


def fit_heston(q, noise, L, gap):
    mean = q.groupby("sym").v.transform("mean")
    x, xn = q.v / mean, q.v_n / mean
    obs = x.var()
    cv2_day = (obs - noise) / (1 + noise)
    ok = xn.notna()
    r1 = float(np.clip(np.corrcoef(x[ok], xn[ok])[0, 1] * obs / cv2_day, 0.01, 0.995))
    corr = lambda k: np.exp(-k * gap) * ((1 - np.exp(-k * L)) / (k * L)) ** 2 / block_var(k * L)
    k = brentq(lambda v: corr(v) - r1, 1e-4, 200)
    return float(k), float(cv2_day / block_var(k * L))


def simulate_scalings(k, cv2, steps, n_paths=300000, trail=72, m=6, seed=0):
    g = np.random.default_rng(seed)
    dt, xi2 = 1 / steps, 2 * k * cv2
    e = np.exp(-k * dt)
    c, df = xi2 * (1 - e) / (4 * k), 4 * k / xi2
    V = g.gamma(1 / cv2, cv2, n_paths)
    past, r = np.zeros(n_paths), np.empty((m, n_paths))
    for j in range(trail + m):
        Vn = c * g.noncentral_chisquare(df, V * e / c)
        z = g.standard_normal(n_paths) * np.sqrt(0.5 * (V + Vn) * dt)
        if j < trail:
            past += z ** 2
        else:
            r[j - trail] = z
        V = Vn
    S = -(ac_inventory(np.arange(m) / m, 1.0, 1.5)[:, None] * r).sum(0)
    return dict(long_run=float(stats.kurtosis(S)), ex_ante=float(stats.kurtosis(S / np.sqrt(past * m / trail))),
                realized=float(stats.kurtosis(S / np.sqrt((r ** 2).sum(0)))))


a8 = {}
for name, path in SAMPLES.items():
    d = pd.read_csv(path)
    groups = {"pooled": d} if name == "short" else {"pooled_ex_CL": d[d.sym != "CL"]}
    groups.update({s: d[d.sym == s] for s in sorted(d.sym.unique()) if not (name == "long" and s == "CL")})
    a8[name] = {}
    for lab, g in groups.items():
        e = dict(data=dict(long_run=float(stats.kurtosis(g.S_uncond)), ex_ante=float(stats.kurtosis(g.S_exante)),
                           realized=float(stats.kurtosis(g.S_expost))))
        q, noise = day_table(g)
        for cn, c in CLOCKS.items():
            k, cv2 = fit_heston(q, noise, c["L"], c["gap"])
            sims = [simulate_scalings(k, cv2, c["steps"], seed=s) for s in range(3)]
            e[cn] = dict(half_life_days=float(np.log(2) / k), cv2=cv2,
                         **{q: [float(np.mean([s[q] for s in sims])), float(min(s[q] for s in sims)), float(max(s[q] for s in sims))]
                            for q in ("long_run", "ex_ante", "realized")})
            if lab.startswith("pooled"):
                # resample trading days (all contracts of a day together), refit, resimulate
                by_day = {dd: gg for dd, gg in day_table(g)[0].groupby("day")}
                dd = np.array(sorted(by_day))
                bs = []
                for b in range(100):
                    qb = pd.concat([by_day[x] for x in rng.choice(dd, len(dd))])
                    kb, cb = fit_heston(qb, noise, c["L"], c["gap"])
                    bs.append(simulate_scalings(kb, cb, c["steps"], n_paths=60000, seed=b))
                e[cn]["bootstrap_95"] = {z: [float(v) for v in np.percentile([x[z] for x in bs], [2.5, 97.5])] for z in ("long_run", "ex_ante")}
            if lab == "pooled":
                e[cn]["by_window_minutes"] = {str(5 * mm): {z: float(np.mean([simulate_scalings(k, cv2, c["steps"], m=mm, seed=s)[z] for s in range(3)]))
                                                            for z in ("long_run", "ex_ante")} for mm in (3, 6, 12)}
        a8[name][lab] = e
        if lab.startswith("pooled"):
            print("A8", name, lab, json.dumps(e))
out["A8_heston_estimated"] = a8

# ------------------------------------------------------------------ A9 scheduled announcements
fomc = pd.to_datetime(pd.read_csv("calendars/fomc_scheduled_meetings.csv", comment="#").date)
statement_days = set(fomc.dt.strftime("%Y-%m-%d"))
minutes_days = set((fomc + pd.Timedelta(days=21)).dt.strftime("%Y-%m-%d"))


def flag_events(d):
    """Event type of each window ('' if none), from information known in advance."""
    ev = np.full(len(d), "", dtype=object)
    wd = pd.to_datetime(d.day).dt.dayofweek.to_numpy()
    ev[((d.sym == "CL") & (wd == 2) & (d.start == "10:30")).to_numpy()] = "petroleum_report"
    ev[(d.day.isin(minutes_days) & (d.start == "14:00")).to_numpy()] = "fomc_minutes"
    ev[(d.day.isin(statement_days) & (d.start == "14:00")).to_numpy()] = "fomc_statement"
    ev[(d.day.isin(statement_days) & (d.start == "14:30")).to_numpy()] = "fomc_press_conference"
    return ev


def m4_share(x, mask):
    c = (x - x.mean()) ** 4
    return float(c[mask].sum() / c.sum())


a9 = {}
for name, path in SAMPLES.items():
    d = pd.read_csv(path)
    d["event"] = flag_events(d)
    flagged = (d.event != "").to_numpy()
    x = d.S_exante.to_numpy()
    burst = (d.rv / d.exante).to_numpy()
    top = np.abs(x) >= np.quantile(np.abs(x), 0.99)
    res = dict(n_windows=int(len(d)), n_flagged=int(flagged.sum()), share_flagged=float(flagged.mean()),
               by_event={e: dict(n=int((d.event == e).sum()), median_burst=float(np.median(burst[(d.event == e).to_numpy()])),
                                 share_of_fourth_moment=m4_share(x, (d.event == e).to_numpy()))
                         for e in sorted(set(d.event) - {""})},
               median_burst_flagged=float(np.median(burst[flagged])), median_burst_other=float(np.median(burst[~flagged])),
               share_of_fourth_moment_flagged=m4_share(x, flagged),
               share_of_top1pct_flagged=float(flagged[top].mean()),
               ex_ante_all=kci(x), ex_ante_without_flagged=kci(x[~flagged]), ex_ante_flagged_only=kci(x[flagged]),
               long_run_all=float(stats.kurtosis(d.S_uncond)), long_run_without_flagged=float(stats.kurtosis(d.S_uncond[~flagged])))
    # calendar-aware scaling, out of sample: multipliers from the first half of the days, applied to the second half
    days = sorted(d.day.unique())
    cut = days[len(days) // 2]
    first, second = d[d.day < cut], d[d.day >= cut].copy()
    base = float((first.rv / first.exante)[first.event == ""].mean())
    mult = {}
    for e in sorted(set(first.event) - {""}):
        g = first[first.event == e]
        if len(g) >= 20:
            mult[e] = float((g.rv / g.exante).mean() / base)
    scale = second.event.map(mult).fillna(1.0).to_numpy()
    x2 = second.S_exante.to_numpy()
    res["calendar_scaling"] = dict(first_half_until=cut, variance_multipliers=mult, n_second_half=int(len(second)),
                                   n_second_half_rescaled=int((scale != 1).sum()),
                                   ex_ante=kci(x2), ex_ante_calendar_aware=kci(x2 / np.sqrt(scale)))
    a9[name] = res
    print("A9", name, json.dumps({k: v for k, v in res.items() if k != "by_event"}, default=float)[:900])
    print("   by event", {e: (v["n"], round(v["median_burst"], 2), round(v["share_of_fourth_moment"], 3)) for e, v in res["by_event"].items()})

# check of the calendar against the data (long sample): variance bursts in the 14:00 and 14:30 windows
d = pd.read_csv(SAMPLES["long"])
b = d[d.start.isin(["14:00", "14:30"])].assign(b=lambda t: t.rv / t.exante).groupby("day").b.median()
on = b[b.index.isin(statement_days)]
off = b[~b.index.isin(statement_days | minutes_days)]
a9["calendar_check"] = dict(statement_days_in_sample=int(len(on)), median_burst_statement_days=float(on.median()),
                            median_burst_other_days=float(off.median()),
                            share_of_statement_days_above_p90_of_other_days=float((on > off.quantile(0.9)).mean()))
print("A9 calendar check", a9["calendar_check"])
out["A9_scheduled_announcements"] = a9

json.dump(out, open("results/paperA_identification.json", "w"), indent=2)
