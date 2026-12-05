"""Discrete-time execution environment and benchmark policies.

Finite horizon, n steps of length dt = 1/n (horizon units).  At step k the agent
sells x_k = a_k * I_k (a_k in [0,1]); the final step liquidates what is left.
Execution price  P_k - eta * x_k / dt  (linear temporary impact).
Running reward   r_k = -(eta x_k^2/dt + lam sigma_k^2 I_{k+1}^2 dt) / scale,
which is the discretised AC cost functional with the local variance sigma_k^2.
Price follows the normalised Heston model of execdrl.model (P0 = 1).

The episode cost (implementation shortfall, price units) is
    C = sum_k x_k (P0 - P_k + eta x_k/dt),
and is reported in bps as C / Q * 1e4.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .model import ACParams, HestonParams, simulate_heston, ac_objective


class ExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ac: ACParams = None, hp: HestonParams = None, n_steps=50,
                 n_paths=20000, seed=0):
        super().__init__()
        self.ac = ac or ACParams()
        self.hp = hp or HestonParams()
        self.n = n_steps
        self.dt = 1.0 / n_steps
        self.rng = np.random.default_rng(seed)
        self.dP, self.Vrel = simulate_heston(self.hp, self.ac.sigma, n_paths, n_steps, self.rng)
        self.scale = ac_objective(self.ac.Q, self.ac.eta, self.ac.lam, self.ac.sigma)
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32)
        self.path = 0

    def _obs(self):
        return np.array([self.I / self.ac.Q, self.k / self.n,
                         np.sqrt(self.Vrel[self.path, self.k])], dtype=np.float32)

    def reset(self, seed=None, options=None, path=None):
        super().reset(seed=seed)
        self.path = int(self.rng.integers(len(self.dP))) if path is None else path
        self.k, self.I, self.P, self.cost = 0, self.ac.Q, 1.0, 0.0
        self.traj = [self.I]
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action).ravel()[0], 0.0, 1.0))
        if self.k == self.n - 1:
            a = 1.0
        x = a * self.I
        eta, lam, dt = self.ac.eta, self.ac.lam, self.dt
        s2 = self.ac.sigma ** 2 * self.Vrel[self.path, self.k]
        self.cost += x * (1.0 - self.P + eta * x / dt)
        self.I -= x
        r = -(eta * x ** 2 / dt + lam * s2 * self.I ** 2 * dt) / self.scale
        self.P += self.dP[self.path, self.k]
        self.k += 1
        self.traj.append(self.I)
        done = self.k >= self.n
        info = {"cost": self.cost, "is_bps": self.cost / self.ac.Q * 1e4}
        return self._obs(), r, done, False, info


# ---------------------------------------------------------------------------
# Benchmarks (all return the fraction of current inventory to sell)
# ---------------------------------------------------------------------------
def twap_policy(env):
    return 1.0 / (env.n - env.k)


def _ac_fraction(env, kappa):
    tau = 1.0 - env.k * env.dt          # remaining time
    tau_next = tau - env.dt
    if tau_next <= 1e-12:
        return 1.0
    return 1.0 - np.sinh(kappa * tau_next) / np.sinh(kappa * tau)


def ac_static_policy(env):
    """Almgren-Chriss with the long-run volatility sigma (re-optimised from current I)."""
    return _ac_fraction(env, env.ac.kappa)


def ac_adaptive_policy(env):
    """AC re-solved each step with the current local volatility (a natural adaptive baseline)."""
    s2 = env.ac.sigma ** 2 * env.Vrel[env.path, env.k]
    return _ac_fraction(env, np.sqrt(env.ac.lam * s2 / env.ac.eta))


def run_policy(env, policy, paths):
    """Run a benchmark (callable env->fraction) or an SB3 model on given path indices."""
    costs, objs, trajs = [], [], []
    for p in paths:
        obs, _ = env.reset(path=p)
        done, obj = False, 0.0
        while not done:
            if callable(policy):
                a = np.array([policy(env)])
            else:
                a, _ = policy.predict(obs, deterministic=True)
            obs, r, done, _, info = env.step(a)
            obj += -r * env.scale
        costs.append(info["cost"])
        objs.append(obj)
        trajs.append(env.traj)
    return np.array(costs), np.array(objs), np.array(trajs)
