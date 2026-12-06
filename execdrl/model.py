"""Core models for the optimal-execution study.

Units
-----
Time is measured in units of the execution horizon, so T = 1.  The arrival
price is normalised to P0 = 1, so an implementation shortfall of x price units
on Q contracts equals x / Q * 1e4 basis points.  With the paper's parameters
(eta = 2.5e-7, lambda = 0.05, sigma = 0.02) this gives kappa*T ~= 8.94.

The original notebook mixed minutes (kappa*T ~= 268, i.e. instant liquidation)
and years (kappa*T ~= 0.001, i.e. TWAP); every figure produced here uses the
single convention above.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

TRADING_HOURS_PER_YEAR = 252 * 6.5
HORIZON_YEARS = 0.5 / TRADING_HOURS_PER_YEAR  # 30 minutes in years


@dataclass
class ACParams:
    eta: float = 2.5e-7     # temporary impact
    lam: float = 0.05       # risk aversion
    sigma: float = 0.02     # volatility per sqrt(horizon), price units
    T: float = 1.0
    Q: float = 100.0

    @property
    def kappa(self):
        return np.sqrt(self.lam * self.sigma ** 2 / self.eta)


# ---------------------------------------------------------------------------
# Single agent (Almgren-Chriss)
# ---------------------------------------------------------------------------
def ac_inventory(t, Q, kappa, T=1.0):
    if kappa < 1e-12:
        return Q * (1 - t / T)
    return Q * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)


def ac_rate(t, Q, kappa, T=1.0):
    if kappa < 1e-12:
        return np.full_like(t, Q / T, dtype=float)
    return Q * kappa * np.cosh(kappa * (T - t)) / np.sinh(kappa * T)


def ac_objective(Q, eta, lam, sigma, T=1.0):
    """Closed form of min int (eta v^2 + lam sigma^2 I^2) dt = eta Q^2 kappa coth(kappa T)."""
    k = np.sqrt(lam * sigma ** 2 / eta)
    return eta * Q ** 2 * k / np.tanh(k * T)


def discrete_cost(I, eta, lam, sigma, T=1.0):
    """Riemann-sum version of the AC cost functional for a sampled trajectory."""
    n = len(I) - 1
    dt = T / n
    v = -np.diff(I) / dt
    return eta * np.sum(v ** 2) * dt + lam * sigma ** 2 * np.sum(0.5 * (I[:-1] ** 2 + I[1:] ** 2)) * dt


# ---------------------------------------------------------------------------
# Power-law impact: numerical optimum (Remark on non-linear impact)
# ---------------------------------------------------------------------------
def power_impact_optimum(Q, c, p, lam, sigma, T=1.0, n=200):
    """Minimise sum c |v|^p dt + lam sigma^2 I^2 dt over sell schedules (v >= 0).

    The problem is convex for p >= 1, so the discretised optimum converges to
    the continuous one.  Returns (t, I).
    """
    dt = T / n
    x0 = np.full(n, Q / n)

    def f(x):
        I = Q - np.concatenate([[0.0], np.cumsum(x)])
        v = x / dt
        return c * np.sum(v ** p) * dt + lam * sigma ** 2 * np.sum(I[:-1] ** 2) * dt

    def g(x):
        I = Q - np.concatenate([[0.0], np.cumsum(x)])
        v = x / dt
        gi = c * p * v ** (p - 1)
        # d/dx_k of sum_{j} I_j^2 with I_j = Q - sum_{m<j} x_m, j = 0..n-1
        dI = -2 * lam * sigma ** 2 * dt * I[:-1]
        tail = np.concatenate([np.cumsum(dI[::-1])[::-1][1:], [0.0]])
        return gi + tail

    res = minimize(f, x0, jac=g, method="SLSQP", bounds=[(1e-12, None)] * n,
                   constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - Q,
                                 "jac": lambda x: np.ones_like(x)}],
                   options={"maxiter": 2000, "ftol": 1e-14})
    I = Q - np.concatenate([[0.0], np.cumsum(res.x)])
    return np.linspace(0, T, n + 1), I


# ---------------------------------------------------------------------------
# N-player linear-quadratic game
#   J_i = int eta v_i^2 + (alpha/N) v_i sum_j v_j + lam_i sigma^2 I_i^2 dt
# Open-loop Nash: Euler-Lagrange gives  M I'' = D I  with
#   M = 2 eta Id + (alpha/N)(1 1^T + Id),  D = diag(2 lam_i sigma^2)
# ---------------------------------------------------------------------------
def nash_effective_eta(eta, alpha, N, scaled=True):
    """Effective temporary impact in the symmetric Nash equilibrium.

    scaled=True : cost term (alpha/N) v_i sum_j v_j  ->  eta + alpha (N+1) / (2N)
    scaled=False: cost term  alpha    v_i sum_j v_j  ->  eta + alpha (N+1) / 2
    """
    a = alpha / N if scaled else alpha
    return eta + a * (N + 1) / 2.0


def nash_kappa(eta, alpha, lam, sigma, N, scaled=True):
    return np.sqrt(lam * sigma ** 2 / nash_effective_eta(eta, alpha, N, scaled))


def nash_trajectories(t, Q, eta, alpha, lams, sigma, T=1.0, scaled=True):
    """Exact open-loop Nash trajectories for heterogeneous lam_i (and Q_i)."""
    lams = np.asarray(lams, dtype=float)
    N = len(lams)
    Q = np.broadcast_to(np.asarray(Q, dtype=float), (N,))
    a = alpha / N if scaled else alpha
    M = 2 * eta * np.eye(N) + a * (np.ones((N, N)) + np.eye(N))
    d = 2 * lams * sigma ** 2
    # A = M^{-1} D is similar to the symmetric B = D^{1/2} M^{-1} D^{1/2}
    Dh = np.sqrt(d)
    B = Dh[:, None] * np.linalg.inv(M) * Dh[None, :]
    mu, U = np.linalg.eigh(0.5 * (B + B.T))
    V = U / Dh[:, None]
    y0 = np.linalg.solve(V, Q)
    k = np.sqrt(np.maximum(mu, 0))
    Y = np.array([y0[j] * (np.sinh(k[j] * (T - t)) / np.sinh(k[j] * T) if k[j] > 1e-12
                           else 1 - t / T) for j in range(N)])
    return V @ Y  # shape (N, len(t))


def best_response(t, Q, eta, alpha, lam, sigma, v_others_sum, N, scaled=True):
    """Discrete best response of one agent to a fixed aggregate of the others.

    Minimises sum[ eta x_k^2/dt + a x_k S_k + lam sigma^2 I_k^2 dt ] where
    x_k is the amount sold in step k, S_k the others' aggregate amount / dt.
    Exact quadratic programme with the terminal constraint I_n = 0.
    """
    n = len(t) - 1
    dt = t[1] - t[0]
    a = alpha / N if scaled else alpha
    # decision: x in R^n, sum x = Q.  I_k = Q - sum_{m<k} x_m (k=0..n-1)
    L = np.tril(np.ones((n, n)), -1)        # I = Q - L x
    H = 2 * (eta / dt + a / dt) * np.eye(n) + 2 * lam * sigma ** 2 * dt * L.T @ L
    g = a * v_others_sum - 2 * lam * sigma ** 2 * dt * Q * L.T @ np.ones(n)
    # KKT
    K = np.block([[H, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    rhs = np.concatenate([-g, [Q]])
    x = np.linalg.solve(K, rhs)[:n]
    return Q - np.concatenate([[0.0], np.cumsum(x)])


# ---------------------------------------------------------------------------
# Mean-field limit of the symmetric game
#   mean inventory follows AC with eta + alpha/2,
#   deviations from the mean follow AC with eta (alpha enters via the mean only)
# ---------------------------------------------------------------------------
def mfg_inventory(t, I0, eta, alpha, lam, sigma, T=1.0):
    I0 = np.asarray(I0, dtype=float)
    k_bar = np.sqrt(lam * sigma ** 2 / (eta + alpha / 2))
    k_dev = np.sqrt(lam * sigma ** 2 / eta)
    m0 = I0.mean()
    mean = ac_inventory(t, 1.0, k_bar, T)
    dev = ac_inventory(t, 1.0, k_dev, T)
    return m0 * mean[None, :] + (I0 - m0)[:, None] * dev[None, :]


# ---------------------------------------------------------------------------
# Stochastic volatility (normalised so that E[sigma_t^2] = sigma^2)
# ---------------------------------------------------------------------------
@dataclass
class HestonParams:
    kappa: float = 3.5       # per year
    theta: float = 0.04
    xi: float = 0.30
    rho: float = -0.65
    horizon_years: float = HORIZON_YEARS
    stationary_v0: bool = True  # draw V0 from the stationary Gamma law (day-to-day variation)

    @property
    def gamma_shape(self):
        return 2 * self.kappa * self.theta / self.xi ** 2

    @property
    def gamma_scale(self):
        return self.xi ** 2 / (2 * self.kappa)


def simulate_heston(hp: HestonParams, sigma, n_paths, n_steps, rng):
    """Return (dP, Vrel): price increments in normalised units and V_t/theta on the grid.

    dP_k = sigma sqrt(V_k/theta) sqrt(dt) Z^P,  dt = 1/n_steps (horizon units).
    CIR runs in calendar time with full-truncation Euler.
    """
    dt_y = hp.horizon_years / n_steps
    dt = 1.0 / n_steps
    V = np.empty((n_paths, n_steps + 1))
    V[:, 0] = (rng.gamma(hp.gamma_shape, hp.gamma_scale, n_paths) if hp.stationary_v0
               else hp.theta)
    Z1 = rng.standard_normal((n_paths, n_steps))
    Z2 = rng.standard_normal((n_paths, n_steps))
    ZV = hp.rho * Z1 + np.sqrt(1 - hp.rho ** 2) * Z2
    for k in range(n_steps):
        Vp = np.maximum(V[:, k], 0)
        V[:, k + 1] = V[:, k] + hp.kappa * (hp.theta - Vp) * dt_y + hp.xi * np.sqrt(Vp * dt_y) * ZV[:, k]
    Vrel = np.maximum(V, 0) / hp.theta
    dP = sigma * np.sqrt(Vrel[:, :-1] * dt) * Z1
    return dP, Vrel


def heston_excess_kurtosis_theory(w, hp: HestonParams):
    """Excess kurtosis of IS = const + sum_k I_k dP_k for rho = 0.

    IS | V ~ N(m, X),  X = sum_k w_k V_k  with w_k = sigma^2 I_k^2 dt / theta.
    Normal variance mixture  =>  excess kurtosis = 3 Var(X) / E[X]^2.
    Uses the exact CIR covariance on the grid (calendar time).
    """
    n = len(w)
    s = np.arange(n) * hp.horizon_years / n
    S, Tt = np.meshgrid(s, s, indexing="ij")
    lo, hi = np.minimum(S, Tt), np.maximum(S, Tt)
    k, th, xi = hp.kappa, hp.theta, hp.xi
    if hp.stationary_v0:
        cov = th * xi ** 2 / (2 * k) * np.exp(-k * (hi - lo))
    else:  # V0 = theta
        var_lo = th * xi ** 2 / (2 * k) * (1 - np.exp(-2 * k * lo))
        cov = np.exp(-k * (hi - lo)) * var_lo
    EX = th * np.sum(w)
    VarX = w @ cov @ w
    return 3 * VarX / EX ** 2


def simulate_rfsv(H, nu, sigma, n_paths, n_steps, rng, horizon_years=HORIZON_YEARS,
                  stationary_scale=True):
    """Rough fractional stochastic volatility (Gatheral-Jaisson-Rosenbaum):
    V_t = V_0 exp(nu W^H_t - nu^2 t^{2H}/2), W^H fractional BM in calendar years.

    V_0 is log-normal with log-variance nu^2 (stationary_scale) so the day-to-day
    variance mixture is held fixed across H and only intra-horizon roughness varies.
    Exact fBm via Cholesky of the covariance on the grid.
    Returns (dP, Vrel) normalised so that E[Vrel] = 1.
    """
    tt = np.arange(1, n_steps + 1) * horizon_years / n_steps
    S, Tt = np.meshgrid(tt, tt, indexing="ij")
    C = 0.5 * (S ** (2 * H) + Tt ** (2 * H) - np.abs(S - Tt) ** (2 * H))
    Lc = np.linalg.cholesky(C + 1e-14 * np.eye(n_steps))
    WH = rng.standard_normal((n_paths, n_steps)) @ Lc.T
    WH = np.concatenate([np.zeros((n_paths, 1)), WH], axis=1)
    tfull = np.concatenate([[0.0], tt])
    logV0 = (nu * rng.standard_normal((n_paths, 1)) - 0.5 * nu ** 2) if stationary_scale else 0.0
    Vrel = np.exp(logV0 + nu * WH - 0.5 * nu ** 2 * tfull[None, :] ** (2 * H))
    dP = sigma * np.sqrt(Vrel[:, :-1] / n_steps) * rng.standard_normal((n_paths, n_steps))
    return dP, Vrel


def rfsv_excess_kurtosis_theory(w, H, nu, horizon_years=HORIZON_YEARS):
    """Excess kurtosis of IS under RFSV with V_0 fixed and independent price noise.

    X = sum_k w_k Vrel_k,  Vrel_t = exp(nu W^H_t - nu^2 t^{2H}/2)  =>
    E[Vrel_t] = 1,  Cov(Vrel_s, Vrel_t) = exp(nu^2 C_H(s,t)) - 1,
    excess kurtosis = 3 Var(X) / E[X]^2.
    """
    n = len(w)
    s = np.arange(n) * horizon_years / n
    S, Tt = np.meshgrid(s, s, indexing="ij")
    C = 0.5 * (S ** (2 * H) + Tt ** (2 * H) - np.abs(S - Tt) ** (2 * H))
    cov = np.expm1(nu ** 2 * C)
    return 3 * (w @ cov @ w) / np.sum(w) ** 2


def cvar(x, alpha):
    q = np.quantile(x, alpha)
    return x[x >= q].mean()


# ---------------------------------------------------------------------------
# N-player game with permanent price impact (price channel)
#   P_t = P_0 + sigma W_t - gamma * sum_j (Q_j - I_j(t)),  execution price P_t - eta v_i
#   E[IS_i] + lam_i Var = int eta v_i^2 + gamma v_i sum_{j != i}(Q_j - I_j) + lam_i sigma^2 I_i^2 dt + gamma Q_i^2/2
# Open-loop Nash (Euler-Lagrange):  2 eta I_i'' + gamma sum_{j!=i} I_j' = 2 lam_i sigma^2 I_i
# ---------------------------------------------------------------------------
def perm_nash_symmetric(t, Q, eta, gamma, lam, sigma, N, T=1.0):
    """Closed-form symmetric equilibrium: I = A e^{r1 t} + B e^{r2 t},
    with r the roots of 2 eta r^2 + gamma (N-1) r - 2 lam sigma^2 = 0."""
    c = gamma * (N - 1)
    disc = np.sqrt(c ** 2 + 16 * eta * lam * sigma ** 2)
    r1, r2 = (-c - disc) / (4 * eta), (-c + disc) / (4 * eta)
    if abs(r2) < 1e-12:  # lam = 0: I = A + B e^{r1 t}
        B = Q / (1 - np.exp(r1 * T))
        return Q - B + B * np.exp(r1 * t)
    # A + B = Q,  A e^{r1 T} + B e^{r2 T} = 0 ; use shifted exponentials for stability
    e1, e2 = np.exp(r1 * t), np.exp(r2 * (t - T))
    # I = a e^{r1 t} + b e^{r2 (t-T)}
    M = np.array([[1.0, np.exp(-r2 * T)], [np.exp(r1 * T), 1.0]])
    a, b = np.linalg.solve(M, np.array([Q, 0.0]))
    return a * e1 + b * e2


def perm_nash_general(t, Q, eta, gamma, lams, sigma, T=1.0):
    """Heterogeneous equilibrium by solving the linear two-point BVP exactly
    (first-order system, matrix exponential).  Returns array (N, len(t))."""
    from scipy.linalg import expm
    lams = np.asarray(lams, dtype=float)
    N = len(lams)
    Q = np.broadcast_to(np.asarray(Q, dtype=float), (N,)).copy()
    G = gamma * (np.ones((N, N)) - np.eye(N))
    D = np.diag(2 * lams * sigma ** 2)
    C = np.block([[np.zeros((N, N)), np.eye(N)], [D / (2 * eta), -G / (2 * eta)]])
    Phi = expm(C * T)
    v0 = np.linalg.solve(Phi[:N, N:], -Phi[:N, :N] @ Q)
    z0 = np.concatenate([Q, v0])
    return np.array([(expm(C * s) @ z0)[:N] for s in t]).T


def perm_best_response(t, Q, eta, gamma, lam, sigma, others_sold, T=1.0):
    """Exact discrete best response under permanent impact.

    Step k: trader sells x_k at price P0 - gamma*(own+others sold before k) - eta x_k/dt.
    Cost  sum eta x_k^2/dt + gamma x_k (X_{<k} + Y_{<k}) + lam sigma^2 I_{k+1}^2 dt,
    with Y the others' cumulative sales (given).  Quadratic programme with sum x = Q.
    """
    n = len(t) - 1
    dt = T / n
    L = np.tril(np.ones((n, n)), -1)           # X_{<k} = L x
    U = np.tril(np.ones((n, n)))                # X_{<=k} = U x ; I_{k+1} = Q - U x
    Ycum = np.concatenate([[0.0], np.cumsum(others_sold)[:-1]])
    H = 2 * eta / dt * np.eye(n) + gamma * (L + L.T) + 2 * lam * sigma ** 2 * dt * U.T @ U
    g = gamma * Ycum - 2 * lam * sigma ** 2 * dt * Q * U.T @ np.ones(n)
    K = np.block([[H, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    x = np.linalg.solve(K, np.concatenate([-g, [Q]]))[:n]
    return Q - np.concatenate([[0.0], np.cumsum(x)])


def perm_discrete_nash(n, Q, eta, gamma, lam, sigma, N, T=1.0):
    """Exact symmetric Nash equilibrium of the n-step discrete game (each player
    solves the quadratic programme of perm_best_response; stacking the first-order
    conditions with x_j = x_i gives one linear system).  Converges to
    perm_nash_symmetric at rate O(T/n)."""
    dt = T / n
    L = np.tril(np.ones((n, n)), -1)
    U = np.tril(np.ones((n, n)))
    H = 2 * eta / dt * np.eye(n) + gamma * (L + L.T) + 2 * lam * sigma ** 2 * dt * U.T @ U
    A = H + gamma * (N - 1) * L
    c = 2 * lam * sigma ** 2 * dt * Q * U.T @ np.ones(n)
    K = np.block([[A, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    x = np.linalg.solve(K, np.concatenate([c, [Q]]))[:n]
    return np.linspace(0, T, n + 1), Q - np.concatenate([[0.0], np.cumsum(x)])


def perm_mfg(t, I0, eta, gamma_tilde, lam, sigma, T=1.0):
    """Mean-field limit with gamma = gamma_tilde / N: the mean solves
    2 eta m'' + gamma_tilde m' = 2 lam sigma^2 m, deviations follow AC with eta."""
    I0 = np.asarray(I0, dtype=float)
    m = perm_nash_symmetric(t, 1.0, eta, gamma_tilde, lam, sigma, N=2, T=T)  # gamma*(N-1)=gamma_tilde
    dev = ac_inventory(t, 1.0, np.sqrt(lam * sigma ** 2 / eta), T)
    m0 = I0.mean()
    return m0 * m[None, :] + (I0 - m0)[:, None] * dev[None, :]


def perm_nash_general_fd(t, Q, eta, gamma, lams, sigma, T=1.0, M=4000):
    """Heterogeneous equilibrium by second-order finite differences of the
    Euler-Lagrange system  2 eta I'' + gamma (11^T - Id) I' = diag(2 lam sigma^2) I,
    I(0) = Q, I(T) = 0 (sparse solve).  Unlike perm_nash_general (matrix exponential),
    it stays well conditioned when gamma*N*T/eta is large.  Returns (N, len(t))."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    lams = np.asarray(lams, dtype=float)
    N = len(lams)
    Q = np.broadcast_to(np.asarray(Q, dtype=float), (N,)).copy()
    h = T / M
    G = gamma * (np.ones((N, N)) - np.eye(N))
    A0 = 2 * eta / h ** 2 * np.eye(N)
    Am = A0 - G / (2 * h)          # coefficient of I_{k-1}
    Ap = A0 + G / (2 * h)          # coefficient of I_{k+1}
    Ac = -2 * A0 - np.diag(2 * lams * sigma ** 2)
    K = M - 1                      # interior nodes 1..M-1
    blocks = sp.block_diag([sp.csr_matrix(Ac)] * K, format="lil")
    for k in range(K):
        if k > 0:
            blocks[k * N:(k + 1) * N, (k - 1) * N:k * N] = Am
        if k < K - 1:
            blocks[k * N:(k + 1) * N, (k + 1) * N:(k + 2) * N] = Ap
    rhs = np.zeros(K * N)
    rhs[:N] = -Am @ Q              # boundary I_0 = Q ; I_M = 0 contributes nothing
    sol = spla.spsolve(blocks.tocsc(), rhs).reshape(K, N)
    grid = np.linspace(0, T, M + 1)
    full = np.vstack([Q, sol, np.zeros(N)])
    return np.array([np.interp(t, grid, full[:, i]) for i in range(N)])
