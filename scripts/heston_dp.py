"""Paper B, experiment B7: the exact optimum of the single-agent learning problem
under Heston volatility, as a benchmark for PPO and for the adaptive rule.

The MDP of execdrl.env.ExecutionEnv has stage cost
    eta x_k^2 / dt + lam sigma^2 y_k I_{k+1}^2 dt,   y_k = V_k / theta,
with the last step forced to liquidate.  The price does not enter the cost, so the
value function is quadratic in inventory, V_k(I, y) = A_k(y) I^2, and
    C_k(y) = lam sigma^2 y dt + E[A_{k+1}(y_{k+1}) | y_k = y],
    A_k(y) = alpha C_k / (alpha + C_k),   alpha = eta / dt,   A_{n-1} = alpha,
with optimal fraction sold a_k(y) = C_k / (alpha + C_k) in [0, 1]. The expectation
uses the simulator's own full-truncation Euler step for the CIR variance
(Gauss-Hermite quadrature, interpolation on a y-grid).  The correlation rho plays
no role.  E[A_0(y_0)] Q^2 is the optimal expected objective; the DP policy is also
run on the held-out paths used for PPO (common random numbers).

Usage: python scripts/heston_dp.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.env import ExecutionEnv, ac_adaptive_policy, ac_static_policy, run_policy, twap_policy  # noqa: E402
from execdrl.model import ACParams, HestonParams  # noqa: E402

ac, hp = ACParams(), HestonParams()
n = 50
dt = 1.0 / n
dt_y = hp.horizon_years / n
alpha = ac.eta / dt
c = ac.lam * ac.sigma ** 2 * dt

ygrid = np.linspace(0.0, stats.gamma.ppf(1 - 1e-7, hp.gamma_shape, scale=hp.gamma_scale) / hp.theta * 1.2, 1500)
z, wq = np.polynomial.hermite_e.hermegauss(40)
wq = wq / wq.sum()
V = ygrid * hp.theta
Vn = V[:, None] + hp.kappa * (hp.theta - V[:, None]) * dt_y + hp.xi * np.sqrt(V[:, None] * dt_y) * z[None, :]
Yn = np.maximum(Vn, 0) / hp.theta                       # next relative variance, per node

A = np.empty((n, len(ygrid)))
frac = np.ones((n, len(ygrid)))
A[n - 1] = alpha
for k in range(n - 2, -1, -1):
    EA = (np.interp(Yn, ygrid, A[k + 1]) * wq).sum(1)
    Ck = c * ygrid + EA
    A[k] = alpha * Ck / (alpha + Ck)
    frac[k] = Ck / (alpha + Ck)

yy = np.linspace(1e-9, ygrid[-1], 200001)
opt_expected = float(np.trapezoid(np.interp(yy, ygrid, A[0]) * stats.gamma.pdf(yy * hp.theta, hp.gamma_shape, scale=hp.gamma_scale) * hp.theta, yy) * ac.Q ** 2)


def dp_policy(env):
    return float(np.interp(env.Vrel[env.path, env.k], ygrid, frac[env.k]))


res = {"experiment_id": "B7", "optimal_expected_objective": opt_expected, "seeds": {}}
try:
    from stable_baselines3 import PPO
except ImportError:
    PPO = None
for seed in [0, 1, 2]:
    env = ExecutionEnv(n_paths=2000, seed=10_000 + seed)
    paths = range(2000)
    obj = {}
    for name, pol in [("DP_optimal", dp_policy), ("AC-adaptive", ac_adaptive_policy), ("AC", ac_static_policy), ("TWAP", twap_policy)]:
        obj[name] = run_policy(env, pol, paths)[1]
    f = f"results/ppo_seed{seed}.zip"
    if PPO is not None and os.path.exists(f):
        obj["PPO"] = run_policy(env, PPO.load(f), paths)[1]
    base = obj["DP_optimal"]
    r = {}
    for name, o in obj.items():
        d = o - base
        r[name] = dict(mean_objective=float(o.mean()), gap_to_optimal_pct=float(100 * (o.mean() / base.mean() - 1)),
                       paired_diff=float(d.mean()), paired_se=float(d.std(ddof=1) / np.sqrt(len(d))))
    res["seeds"][str(seed)] = r
    print(seed, {k: f"{v['gap_to_optimal_pct']:+.3f}% (se {100 * v['paired_se'] / base.mean():.3f})" for k, v in r.items()}, flush=True)
names = list(res["seeds"]["0"])
res["pooled_gap_to_optimal_pct"] = {k: float(np.mean([res["seeds"][s][k]["gap_to_optimal_pct"] for s in res["seeds"] if k in res["seeds"][s]])) for k in names}
res["dp_mc_objective_mean"] = float(np.mean([res["seeds"][s]["DP_optimal"]["mean_objective"] for s in res["seeds"]]))
json.dump(res, open("results/heston_dp.json", "w"), indent=2)
print("optimal expected objective", opt_expected, "DP on held-out paths", res["dp_mc_objective_mean"])
print(json.dumps(res["pooled_gap_to_optimal_pct"], indent=1))
