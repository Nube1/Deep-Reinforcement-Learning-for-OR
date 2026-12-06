"""Paper B, experiment B6: checks and sensitivity for the permanent-impact game.

B6a  Heterogeneous risk aversion: the boundary-value problem is uniquely solvable
     (Theorem: energy argument); report the smallest singular value of Phi_12
     relative to its largest over random lambda_i in [0, 0.2], sizes and N.
B6b  Competition accelerates selling: max_t (m_N(t) - m_AC(t)) <= 0 on a grid of
     (N, gamma, lambda) including lambda = 0 (Proposition, maximum principle).
B6c  Cost of competition vs kappa*T and N at fixed gamma, with the accounting made
     explicit: per-trader cost = temporary + risk + permanent, where the permanent
     part gamma*N*Q^2/2 is the same in equilibrium and in the cooperative solution.
B6d  Mean-field scaling gamma = gamma_tilde / N: the cost of competition does not
     vanish as N grows; it converges to that of the mean-field equilibrium.

Usage: python scripts/paperB_extras.py
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import ACParams, ac_inventory, perm_nash_symmetric  # noqa: E402

p = ACParams()
rng = np.random.default_rng(3)
t = np.linspace(0, 1, 4001)
out = {"experiment_id": "B6"}


def sep_cost(I, lam, sigma, eta=p.eta):
    v = -np.gradient(I, t)
    return float(np.trapezoid(eta * v ** 2 + lam * sigma ** 2 * I ** 2, t))


# ---------------------------------------------------------------- B6a
worst = []
for _ in range(300):
    N = int(rng.integers(2, 21))
    lam = rng.uniform(0, 0.2, N)
    lam[rng.integers(N)] = 0.0                       # always include a risk-neutral trader
    g = 10 ** rng.uniform(-7, -5.3)
    D = np.diag(2 * lam * p.sigma ** 2)
    G = g * (np.ones((N, N)) - np.eye(N))
    C = np.block([[np.zeros((N, N)), np.eye(N)], [D / (2 * p.eta), -G / (2 * p.eta)]])
    s = np.linalg.svd(expm(C)[:N, N:], compute_uv=False)
    worst.append(dict(N=N, gamma=g, smin_over_smax=float(s[-1] / s[0])))
out["B6a_phi12"] = dict(n_cases=len(worst), min_ratio=min(w["smin_over_smax"] for w in worst),
                        worst=min(worst, key=lambda w: w["smin_over_smax"]))
print("B6a", out["B6a_phi12"])

# ---------------------------------------------------------------- B6b
viol = []
for N in [2, 5, 10, 20, 50]:
    for g in [1e-7, 1e-6, 1e-5]:
        for lam in [0.0, 0.01, 0.05, 0.2]:
            mN = perm_nash_symmetric(t, 1.0, p.eta, g, lam, p.sigma, N)
            k = np.sqrt(lam * p.sigma ** 2 / p.eta)
            mA = ac_inventory(t, 1.0, k) if k > 0 else 1 - t
            viol.append(float(np.max(mN - mA)))
out["B6b_sell_faster"] = dict(n_cases=len(viol), max_violation=max(viol))
print("B6b", out["B6b_sell_faster"])

# ---------------------------------------------------------------- B6c
g0 = 1e-6
sens = {}
for kT in [1.0, 3.0, 8.94]:
    sig = np.sqrt(kT ** 2 * p.eta / p.lam)
    Ia = ac_inventory(t, p.Q, kT)
    sa = sep_cost(Ia, p.lam, sig)
    row = {}
    for N in [2, 5, 10, 20]:
        I = perm_nash_symmetric(t, p.Q, p.eta, g0, p.lam, sig, N)
        sn = sep_cost(I, p.lam, sig)
        perm = g0 * N * p.Q ** 2 / 2
        row[str(N)] = dict(total_ratio=(sn + perm) / (sa + perm), temp_risk_ratio=sn / sa,
                           I_quarter=float(np.interp(0.25, t, I)))
    sens[str(kT)] = dict(sigma=float(sig), by_N=row)
    print("B6c kT", kT, {N: round(v["total_ratio"], 3) for N, v in row.items()})
out["B6c_sensitivity"] = sens

# ---------------------------------------------------------------- B6d
gt = 1e-5
Ia = ac_inventory(t, p.Q, p.kappa)
sa = sep_cost(Ia, p.lam, p.sigma)
mf = {}
for N in [2, 5, 10, 20, 50, 100, 1000]:
    I = perm_nash_symmetric(t, p.Q, p.eta, gt / N, p.lam, p.sigma, N)
    sn = sep_cost(I, p.lam, p.sigma)
    perm = gt * p.Q ** 2 / 2
    mf[str(N)] = dict(total_ratio=(sn + perm) / (sa + perm), temp_risk_ratio=sn / sa)
Im = perm_nash_symmetric(t, p.Q, p.eta, gt, p.lam, p.sigma, 2)       # gamma*(N-1) = gamma_tilde: the limit
sm = sep_cost(Im, p.lam, p.sigma)
mf["limit"] = dict(total_ratio=(sm + gt * p.Q ** 2 / 2) / (sa + gt * p.Q ** 2 / 2), temp_risk_ratio=sm / sa)
out["B6d_meanfield_cost"] = dict(gamma_tilde=gt, by_N=mf)
print("B6d", {k: round(v["total_ratio"], 4) for k, v in mf.items()})
json.dump(out, open("results/paperB_extras.json", "w"), indent=2)
