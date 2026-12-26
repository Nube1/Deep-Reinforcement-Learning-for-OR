"""Paper B, experiment B8: four checks on the scope of the benchmark claims.

B8a  Cost of competition in closed form.  Multiplying the mean equation by m and
     integrating gives int(eta m'^2 + lam sigma^2 m^2) = -eta m'(0) - c/4 with
     c = gamma (N-1).  The per-trader cost ratio to the cooperative solution is
        R = (eta |m'(0)| - c/4 + gamma N/2) / (eta kappa coth(kappa T) + gamma N/2).
     It tends to 3/2 at fixed gamma, and to the mean-field value at gamma = gt/N.
B8b  Unequal sizes: is every trader's inventory below its stand-alone schedule?
B8c  Discrete against continuous objective at the learning grid n = 50.
B8d  The volatility-adaptive rule when variance moves faster: exact recursion of
     experiment B7 and exact evaluation of the adaptive and static rules, with
     (kappa_V, dispersion) from experiment A8 of the companion paper.

Usage: python scripts/paperB_review_checks.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import (ACParams, HORIZON_YEARS, HestonParams, ac_inventory, ac_objective, discrete_cost,  # noqa: E402
                           perm_discrete_nash, perm_nash_symmetric)

p = ACParams()
out = {"experiment_id": "B8"}


def m_slope0(c):
    """|m'(0)| for 2 eta m'' + c m' = 2 lam sigma^2 m, m(0)=1, m(1)=0."""
    d = np.sqrt(c ** 2 + 16 * p.eta * p.lam * p.sigma ** 2)
    r1, r2 = (-c - d) / (4 * p.eta), (-c + d) / (4 * p.eta)
    a = 1 / (1 - np.exp(r1 - r2))
    b = -a * np.exp(r1)
    return -(a * r1 + b * r2 * np.exp(-r2))


def ratio(g, N):
    c = g * (N - 1)
    return (p.eta * m_slope0(c) - c / 4 + g * N / 2) / (p.eta * p.kappa / np.tanh(p.kappa) + g * N / 2)


gt = 1e-5
out["B8a_cost_ratio"] = dict(fixed_gamma={str(N): ratio(1e-6, N) for N in [2, 5, 10, 20, 100, 1000, 10000]},
                             mean_field_limit=(p.eta * m_slope0(gt) - gt / 4 + gt / 2) / (p.eta * p.kappa / np.tanh(p.kappa) + gt / 2))
print("B8a", out["B8a_cost_ratio"])

# ---------------------------------------------------------------- B8b
t = np.linspace(0, 1, 4001)
sizes = {}
for N in [2, 5, 10]:
    for g in [1e-6]:
        m = perm_nash_symmetric(t, 1.0, p.eta, g, p.lam, p.sigma, N)
        d = perm_nash_symmetric(t, 1.0, p.eta, -g, p.lam, p.sigma, 2)
        A = ac_inventory(t, 1.0, p.kappa)
        rows = {}
        for q in [0.1, 0.25, 0.5, 1.0, 1.5, 1.9]:                 # own size / mean size
            I = m + (q - 1) * d
            diff = (I - q * A) / q
            rows[str(q)] = dict(max_above_alone_pct_of_order=float(100 * diff.max()), max_below_alone_pct_of_order=float(-100 * diff.min()),
                                min_inventory_pct_of_order=float(100 * I.min() / q), t_first_short=float(t[np.argmax(I < -1e-9)]) if (I < -1e-9).any() else None)
        sizes[f"N{N}"] = rows
        print("B8b", N, {q: {k: (round(v, 3) if v is not None else None) for k, v in r.items()} for q, r in rows.items()})
out["B8b_unequal_sizes"] = sizes
# I_i has a positive slope at T, so trader i ends short, iff Q_i / Qbar < 1 - m'(T)/d'(T)
h_ = 1e-6
thr = {}
for N in [2, 5, 10]:
    tT = np.array([1 - h_, 1.0])
    mT = perm_nash_symmetric(tT, 1.0, p.eta, 1e-6, p.lam, p.sigma, N)[0]
    dT = perm_nash_symmetric(tT, 1.0, p.eta, -1e-6, p.lam, p.sigma, 2)[0]
    thr[str(N)] = float(1 - mT / dT)
out["B8b_short_threshold"] = thr
print("B8b threshold", thr)

# ---------------------------------------------------------------- B8c
n, N, g = 50, 5, 1e-6
tt = np.linspace(0, 1, n + 1)
_, Id = perm_discrete_nash(n, p.Q, p.eta, g, p.lam, p.sigma, N)


def game_cost(I, opp, g=g):
    x, y = -np.diff(I), -np.diff(opp) * (N - 1)
    X, Y = np.concatenate([[0], np.cumsum(x)[:-1]]), np.concatenate([[0], np.cumsum(y)[:-1]])
    return float(np.sum(p.eta * x ** 2 * n + g * x * (X + Y) + p.lam * p.sigma ** 2 * I[1:] ** 2 / n))


cont = p.Q ** 2 * (p.eta * m_slope0(g * (N - 1)) - g * (N - 1) / 4 + g * N / 2)
Ic = perm_nash_symmetric(tt, p.Q, p.eta, g, p.lam, p.sigma, N)
out["B8c_discrete_vs_continuous"] = dict(n=n, discrete_equilibrium_cost=game_cost(Id, Id), continuous_equilibrium_cost=float(cont),
                                         difference_pct=100 * (game_cost(Id, Id) / cont - 1), sup_inventory_distance=float(np.abs(Id - Ic).max()),
                                         by_n={str(k): None for k in ()})
print("B8c", out["B8c_discrete_vs_continuous"])

# ---------------------------------------------------------------- B8d
z, wq = np.polynomial.hermite_e.hermegauss(40)
wq = wq / wq.sum()


def adaptive_gap(kappa_y, cv2, n=50, sigma=p.sigma):
    """Gap (%) of the adaptive and static rules to the exact optimum; variance y = V/theta, one 30-minute order."""
    dt, dy = 1 / n, HORIZON_YEARS / n
    xi2 = 2 * kappa_y * cv2                                  # xi^2 / theta
    top = stats.gamma.ppf(1 - 1e-7, 1 / cv2, scale=cv2) * 1.2
    y = top * np.linspace(0, 1, 2500) ** 2                   # denser near zero
    Yn = np.maximum(y[:, None] + kappa_y * (1 - y[:, None]) * dy + np.sqrt(xi2 * y[:, None] * dy) * z, 0)
    al, c = p.eta / dt, p.lam * sigma ** 2 * dt
    E = lambda A: (np.interp(Yn, y, A) * wq).sum(1)

    def frac(v, k):                                          # AC fraction with remaining steps, as in execdrl.env
        kp = np.sqrt(np.maximum(p.lam * sigma ** 2 * v / p.eta, 1e-16))
        r = 1 - k * dt
        return 1 - np.sinh(kp * (r - dt)) / np.sinh(kp * r)
    V = {q: np.full(len(y), al) for q in ("opt", "adaptive", "static")}
    for k in range(n - 2, -1, -1):
        C = {q: c * y + E(V[q]) for q in V}
        # stage cost charges the start-of-step variance on post-trade inventory, as in the paper
        V["opt"] = al * C["opt"] / (al + C["opt"])
        for q, a in (("adaptive", frac(y, k)), ("static", frac(np.ones_like(y), k))):
            V[q] = al * a ** 2 + (1 - a) ** 2 * C[q]
    u = (np.arange(200000) + 0.5) / 200000
    y0 = stats.gamma.ppf(u, 1 / cv2, scale=cv2)
    m = {q: float(np.interp(y0, y, V[q]).mean()) for q in V}
    return dict(adaptive_gap_pct=100 * (m["adaptive"] / m["opt"] - 1), static_gap_pct=100 * (m["static"] / m["opt"] - 1),
                half_life_days=float(np.log(2) / kappa_y * 252), cv2=cv2,
                path_sd_of_optimum=float(np.interp(y0, y, V["opt"]).std() * p.Q ** 2))


h = HestonParams()
cases = {"representative": (h.kappa, h.xi ** 2 / (2 * h.kappa * h.theta))}
f = "results/paperA_identification.json"
if os.path.exists(f):
    a8 = json.load(open(f))["A8_heston_estimated"]
    cases["fitted, two-month sample"] = (np.log(2) / a8["short"]["pooled"]["trading"]["half_life_days"] * 252, a8["short"]["pooled"]["trading"]["cv2"])
    e = a8["long"]["pooled_ex_CL"]["trading"]
    cases["fitted, seven-year sample"] = (np.log(2) / e["half_life_days"] * 252, e["cv2"])
res = {}
for lab, (k, cv2) in cases.items():
    res[lab] = adaptive_gap(k, cv2)
    res[lab]["low_risk"] = {q: v for q, v in adaptive_gap(k, cv2, sigma=p.sigma / p.kappa).items() if q.endswith("pct")}   # kappa T = 1
    print("B8d", lab, res[lab])
out["B8d_adaptive_rule"] = res
del out["B8c_discrete_vs_continuous"]["by_n"]
json.dump(out, open("results/paperB_review_checks.json", "w"), indent=2)
