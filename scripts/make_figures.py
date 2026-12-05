"""Generate every analytical / Monte Carlo figure and the numbers quoted in the paper.

All numbers are computed; results/analytic_summary.json records them.
Usage:  python scripts/make_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import (ACParams, HestonParams, ac_inventory, ac_rate, ac_objective,  # noqa: E402
                           best_response, cvar, discrete_cost, heston_excess_kurtosis_theory,
                           mfg_inventory, nash_kappa, nash_trajectories, power_impact_optimum,
                           rfsv_excess_kurtosis_theory, simulate_heston, simulate_rfsv)

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, RED, GREEN, AMBER, GREY = "#1f3b73", "#c0392b", "#1e8449", "#d68910", "#7f8c8d"
p = ACParams()
ALPHA = 5e-8
out = {"params": dict(eta=p.eta, lam=p.lam, sigma=p.sigma, T=p.T, Q=p.Q, alpha=ALPHA, kappa=p.kappa)}
t = np.linspace(0, 1, 1001)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig: AC solution
I = ac_inventory(t, p.Q, p.kappa)
v = ac_rate(t, p.Q, p.kappa)
d2 = np.gradient(np.gradient(I, t), t)
rel_res = np.abs(d2[5:-5] - p.kappa ** 2 * I[5:-5]).max() / (p.kappa ** 2 * p.Q)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(t, I, color=NAVY, lw=2, label=r"$I^*(t)=Q\,\sinh(\kappa(T-t))/\sinh(\kappa T)$")
ax[0].plot(t, p.Q * (1 - t), color=GREY, ls="--", label="TWAP")
ax[0].set(xlabel="$t/T$", ylabel="Inventory (contracts)", title=f"Optimal inventory ($\\kappa T={p.kappa:.2f}$)")
ax[0].legend()
ax[1].plot(t, v, color=RED, lw=2, label=r"$v^*(t)=-\dot I^*(t)$")
ax[1].axhline(p.Q, color=GREY, ls="--", label="TWAP rate $Q/T$")
ax[1].set(xlabel="$t/T$", ylabel="Trading rate (contracts per horizon)", title="Optimal trading rate (front-loaded)")
ax[1].legend()
save(fig, "fig_ac_solution")
out["ac"] = dict(kappaT=p.kappa, I_at_quarter=float(ac_inventory(0.25, p.Q, p.kappa)),
                 I_at_half=float(ac_inventory(0.5, p.Q, p.kappa)), relative_EL_residual=float(rel_res),
                 objective=float(ac_objective(p.Q, p.eta, p.lam, p.sigma)))

# ---------------------------------------------------------------- Fig: power-law impact
c32 = 2.5e-5
tp, Ip = power_impact_optimum(p.Q, c32, 1.5, p.lam, p.sigma)
tp0, Ip0 = power_impact_optimum(p.Q, c32, 1.5, 0.0, p.sigma)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(t, I, color=NAVY, lw=2, label="Linear impact, $p=2$ (AC)")
ax.plot(tp, Ip, color=RED, lw=2, label=r"Power impact $p=3/2$, $\lambda>0$ (numerical optimum)")
ax.plot(tp0, Ip0, color=GREEN, lw=2, ls=":", label=r"Power impact $p=3/2$, $\lambda=0$ (= TWAP)")
ax.plot(t, p.Q * (1 - t) ** (2 / 3), color=GREY, ls="--", label=r"$Q(1-t/T)^{2/3}$ (claimed in draft)")
ax.set(xlabel="$t/T$", ylabel="Inventory (contracts)", title="Optimal schedules under power-law temporary impact")
ax.legend(fontsize=8)
save(fig, "fig_power_impact")
out["power_impact"] = dict(c=c32, max_dev_from_twap_lambda0=float(np.abs(Ip0 - p.Q * (1 - tp0)).max()),
                           I_quarter=float(np.interp(0.25, tp, Ip)), I_half=float(np.interp(0.5, tp, Ip)),
                           claimed_quarter=float(p.Q * 0.75 ** (2 / 3)), claimed_half=float(p.Q * 0.5 ** (2 / 3)))

# ---------------------------------------------------------------- Fig: IS distributions (Heston)
n = 78
tg = np.linspace(0, 1, n + 1)
Ig = ac_inventory(tg, p.Q, p.kappa)
w = p.sigma ** 2 * Ig[:-1] ** 2 * (1 / n) / 0.04
rng = np.random.default_rng(7)
NMC = 200_000
res_k = {}
samples = {}
for label, hp in [("fixed V0", HestonParams(stationary_v0=False)),
                  ("stationary V0", HestonParams(stationary_v0=True)),
                  ("stationary V0, rho=0", HestonParams(stationary_v0=True, rho=0.0))]:
    dP, _ = simulate_heston(hp, p.sigma, NMC, n, rng)
    IS = -(Ig[:-1] * dP).sum(1) / p.Q * 1e4  # stochastic part of IS in bps
    k = stats.kurtosis(IS)
    res_k[label] = dict(mc=float(k), se=float(np.sqrt(24 / NMC)),
                        theory_rho0=float(heston_excess_kurtosis_theory(w, hp)))
    samples[label] = IS
gauss = rng.standard_normal(NMC) * p.sigma * np.sqrt(np.sum(Ig[:-1] ** 2) / n) / p.Q * 1e4
res_k["constant vol"] = dict(mc=float(stats.kurtosis(gauss)), se=float(np.sqrt(24 / NMC)), theory_rho0=0.0)
hp_s = HestonParams()
res_k["limit 3 xi^2/(2 kappa theta)"] = 3 * hp_s.xi ** 2 / (2 * hp_s.kappa * hp_s.theta)
out["kurtosis"] = res_k

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, (lab, x, col) in zip(ax[:2], [("Constant volatility", gauss, NAVY),
                                     ("Heston, stationary $V_0$, $\\rho=-0.65$", samples["stationary V0"], RED)]):
    a.hist(x, bins=150, density=True, color=col, alpha=0.6)
    xx = np.linspace(np.percentile(x, 0.05), np.percentile(x, 99.95), 400)
    a.plot(xx, stats.norm.pdf(xx, x.mean(), x.std()), color="k", lw=1.2, label="Normal, same mean/var")
    a.set_yscale("log")
    a.set(xlim=(xx[0], xx[-1]), ylim=(1e-5, None), xlabel="Stochastic part of IS (bps)", ylabel="Density (log)",
          title=f"{lab}\nexcess kurtosis = {stats.kurtosis(x):.3f}")
    a.legend(fontsize=8)
for lab, x, col in [("constant vol", gauss, NAVY), ("Heston, fixed $V_0=\\theta$", samples["fixed V0"], GREEN),
                    ("Heston, stationary $V_0$", samples["stationary V0"], RED)]:
    z = np.sort((x - x.mean()) / x.std())
    qn = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    idx = np.unique(np.concatenate([np.linspace(0, len(z) - 1, 400).astype(int), np.arange(len(z) - 200, len(z))]))
    ax[2].plot(qn[idx], z[idx], ".", ms=2, color=col, label=lab)
ax[2].plot([-5, 5], [-5, 5], "k--", lw=1)
ax[2].set(xlabel="Normal quantiles", ylabel="Standardised sample quantiles", title="Q-Q plot", xlim=(-5, 5), ylim=(-7, 7))
ax[2].legend(fontsize=8, markerscale=4)
save(fig, "fig_is_distributions")

# CVaR ratio vs alpha, Gaussian with the SAME variance
x = samples["stationary V0"]
x = x - x.mean()
g = rng.standard_normal(len(x)) * x.std()
alphas = np.array([0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995, 0.9999])
ratio = np.array([cvar(x, a) / cvar(g, a) for a in alphas])
# bootstrap band
B = 200
rb = np.empty((B, len(alphas)))
for b in range(B):
    xb = rng.choice(x, len(x))
    gb = rng.standard_normal(len(x)) * x.std()
    rb[b] = [cvar(xb, a) / cvar(gb, a) for a in alphas]
lo, hi = np.percentile(rb, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(1 - alphas, ratio, "o-", color=RED)
ax.fill_between(1 - alphas, lo, hi, color=RED, alpha=0.2, label="95% bootstrap band")
ax.axhline(1, color=GREY, ls="--")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set(xlabel=r"$1-\alpha$", ylabel=r"CVaR$_\alpha$(Heston) / CVaR$_\alpha$(Gaussian, same variance)",
       title="Tail-risk understatement by a variance-matched Gaussian")
ax.legend()
save(fig, "fig_cvar_ratio")
out["cvar_ratio"] = {f"{a}": [float(r), float(l), float(h)] for a, r, l, h in zip(alphas, ratio, lo, hi)}

# ---------------------------------------------------------------- Fig: rough volatility
Hs = [0.5, 0.3, 0.2, 0.1, 0.05]
nu = 1.0
rk = {}
for H in Hs:
    ks = []
    for r in range(4):
        dP, _ = simulate_rfsv(H, nu, p.sigma, 50_000, n, rng, stationary_scale=False)
        ks.append(stats.kurtosis(-(Ig[:-1] * dP).sum(1)))
    rk[H] = dict(mc=float(np.mean(ks)), se=float(np.std(ks, ddof=1) / 2),
                 theory=float(rfsv_excess_kurtosis_theory(w * 0.04, H, nu)))
Hf = np.linspace(0.03, 0.5, 60)
th = [rfsv_excess_kurtosis_theory(w * 0.04, H, nu) for H in Hf]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(Hf, th, color=NAVY, label=r"Exact: $3\,\mathrm{Var}(X)/\mathbb{E}[X]^2$")
ax.errorbar(Hs, [rk[H]["mc"] for H in Hs], yerr=[2 * rk[H]["se"] for H in Hs], fmt="o", color=RED,
            capsize=4, label="Monte Carlo ($\\pm 2$ s.e.)")
ax.set(xlabel="Hurst parameter $H$", ylabel="Excess kurtosis of IS",
       title=f"Rough volatility (RFSV, $\\nu={nu}$), $V_0$ fixed, 30-min horizon")
ax.legend()
save(fig, "fig_rough_vol")
out["rough_vol"] = {str(H): v for H, v in rk.items()}
out["rough_vol_monotone_on_grid"] = bool(np.all(np.diff(th) < 0))

# ---------------------------------------------------------------- Fig: symmetric Nash
Ns = [1, 2, 5, 10, 20]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(Ns)))
for N, c in zip(Ns, cols):
    ax[0].plot(t, ac_inventory(t, p.Q, nash_kappa(p.eta, ALPHA, p.lam, p.sigma, N, scaled=False)), color=c, label=f"N={N}")
ax[0].set(xlabel="$t/T$", ylabel="Inventory per agent", title=r"Unscaled interaction $\alpha\, v_i\sum_j v_j$")
ax[0].legend(fontsize=8)
Nr = np.arange(1, 51)
kap_s = [nash_kappa(p.eta, ALPHA, p.lam, p.sigma, N, scaled=True) for N in Nr]
ax[1].plot(Nr, kap_s, "o-", ms=3, color=NAVY, label=r"Nash, $\eta+\alpha(N+1)/(2N)$")
ax[1].axhline(np.sqrt(p.lam * p.sigma ** 2 / (p.eta + ALPHA / 2)), color=RED, ls="--", label=r"Mean-field limit $\eta+\alpha/2$")
ax[1].axhline(np.sqrt(p.lam * p.sigma ** 2 / (p.eta + ALPHA)), color=GREY, ls=":", label=r"Draft's claim $\eta+\alpha$")
ax[1].set(xlabel="N", ylabel=r"$\kappa_N T$", title=r"Mean-field scaling $(\alpha/N)\, v_i\sum_j v_j$")
ax[1].legend(fontsize=8)
save(fig, "fig_nash")

# numerical check of the closed form by best-response iteration (scaled case)
tb = np.linspace(0, 1, 401)
chk = {}
for N in [2, 5, 20]:
    Ib = ac_inventory(tb, p.Q, p.kappa)
    for _ in range(400):
        vb = -np.diff(Ib) / (tb[1] - tb[0])
        Ib = 0.5 * Ib + 0.5 * best_response(tb, p.Q, p.eta, ALPHA * 20, p.lam, p.sigma, (N - 1) * vb, N, True)
    chk[N] = dict(err_corrected=float(np.abs(Ib - ac_inventory(tb, p.Q, nash_kappa(p.eta, ALPHA * 20, p.lam, p.sigma, N))).max()),
                  err_draft=float(np.abs(Ib - ac_inventory(tb, p.Q, np.sqrt(p.lam * p.sigma ** 2 / (p.eta + ALPHA * 20)))).max()))
out["nash_best_response_check_alpha"] = ALPHA * 20
out["nash_best_response_check"] = chk

# per-agent equilibrium cost vs N (unscaled interaction), exact
costs = []
for N in Ns:
    k = nash_kappa(p.eta, ALPHA, p.lam, p.sigma, N, scaled=False)
    Ii = ac_inventory(t, p.Q, k)
    vi = -np.gradient(Ii, t)
    J = np.trapezoid(p.eta * vi ** 2 + ALPHA * N * vi ** 2 + p.lam * p.sigma ** 2 * Ii ** 2, t)
    costs.append(J)
out["nash_cost_unscaled"] = {str(N): float(c) for N, c in zip(Ns, costs)}

# ---------------------------------------------------------------- Fig: heterogeneous Nash
lams = np.array([0.01, 0.03, 0.05, 0.10, 0.20])
alpha_h = 5e-7
Tr = nash_trajectories(t, p.Q, p.eta, alpha_h, lams, p.sigma, scaled=True)
fig, ax = plt.subplots(figsize=(6.5, 4))
for i, (lm, c) in enumerate(zip(lams, plt.cm.plasma(np.linspace(0.1, 0.85, len(lams))))):
    ax.plot(t, Tr[i], color=c, label=fr"$\lambda_i={lm}$")
    ax.plot(t, ac_inventory(t, p.Q, np.sqrt(lm * p.sigma ** 2 / p.eta)), color=c, ls=":", lw=1)
ax.set(xlabel="$t/T$", ylabel="Inventory", title="Heterogeneous Nash (solid) vs stand-alone AC (dotted)")
ax.legend(fontsize=8)
save(fig, "fig_hetero_nash")
out["hetero"] = dict(alpha=alpha_h, lams=lams.tolist(),
                     I_half_nash=[float(np.interp(0.5, t, Tr[i])) for i in range(len(lams))],
                     I_half_alone=[float(ac_inventory(0.5, p.Q, np.sqrt(lm * p.sigma ** 2 / p.eta))) for lm in lams])

# ---------------------------------------------------------------- Fig: mean-field limit
rng = np.random.default_rng(11)
alpha_m = 5e-7
errs = []
NN = [2, 5, 10, 20, 50, 100, 200]
for N in NN:
    I0 = rng.normal(p.Q, 5, N)
    Tr = np.empty((N, len(t)))
    # symmetric lam, heterogeneous Q_i: exact Nash via linear system
    Tr = nash_trajectories(t, I0, p.eta, alpha_m, [p.lam] * N, p.sigma, scaled=True)
    Mf = mfg_inventory(t, I0, p.eta, alpha_m, p.lam, p.sigma)
    errs.append(np.abs(Tr - Mf).max())
I0 = rng.normal(p.Q, 5, 1000)
Mf = mfg_inventory(t, I0, p.eta, alpha_m, p.lam, p.sigma)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for i in range(60):
    ax[0].plot(t, Mf[i], color=NAVY, alpha=0.15, lw=0.7)
ax[0].plot(t, Mf.mean(0), color=RED, lw=2, label=r"Mean inventory ($\eta+\alpha/2$)")
ax[0].set(xlabel="$t/T$", ylabel="Inventory", title="Mean-field equilibrium, 1000 agents, $I_0\\sim N(100,5^2)$")
ax[0].legend()
ax[1].loglog(NN, errs, "o-", color=NAVY, label="max |N-player Nash - MFG|")
ax[1].loglog(NN, errs[0] * NN[0] / np.array(NN), "--", color=GREY, label="$O(1/N)$")
ax[1].set(xlabel="N", ylabel="sup error (contracts)", title="Convergence of N-player Nash to the MFG solution")
ax[1].legend()
save(fig, "fig_mfg")
out["mfg_convergence"] = {str(N): float(e) for N, e in zip(NN, errs)}

with open("results/analytic_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
