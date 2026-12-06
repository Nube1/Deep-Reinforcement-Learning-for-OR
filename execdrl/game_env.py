"""Execution environment for one trader among N-1 opponents under permanent impact.

Price before step k:  P_k = P_0 + noise - gamma * (all units sold by anyone before step k).
The agent sells x_k = a_k * I_k (a_k in [0,1]; the last step sells the rest) and pays
the temporary cost eta x_k^2 / dt.  Opponents follow a fixed schedule `others`
(total opponent sales per step).  The expected cost plus risk penalty per step is

    eta x_k^2/dt + gamma x_k (X_{<k} + Y_{<k}) + lam sigma^2 I_{k+1}^2 dt,

with X, Y the agent's and opponents' cumulative sales.  This is exactly the
objective of execdrl.model.perm_best_response, so the learned policy can be
compared with the exact discrete best response.  Price noise has zero mean and
does not change the expected objective, so it is omitted from the reward.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GameEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, others, Q=100.0, eta=2.5e-7, gamma=1e-6, lam=0.05, sigma=0.02, scale=None):
        super().__init__()
        self.others = np.asarray(others, dtype=float)
        self.n = len(self.others)
        self.dt = 1.0 / self.n
        self.Q, self.eta, self.gamma, self.lam, self.sigma = Q, eta, gamma, lam, sigma
        self.Ycum = np.concatenate([[0.0], np.cumsum(self.others)[:-1]])
        self.scale = scale or 1.0
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)

    def _obs(self):
        return np.array([self.I / self.Q, self.k / self.n], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.k, self.I, self.X, self.cost = 0, self.Q, 0.0, 0.0
        self.traj = [self.I]
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action).ravel()[0], 0.0, 1.0))
        if self.k == self.n - 1:
            a = 1.0
        x = a * self.I
        c = self.eta * x * x / self.dt + self.gamma * x * (self.X + self.Ycum[self.k])
        self.X += x
        self.I -= x
        c += self.lam * self.sigma ** 2 * self.I ** 2 * self.dt
        self.cost += c
        self.k += 1
        self.traj.append(self.I)
        return self._obs(), -c / self.scale, self.k >= self.n, False, {"objective": self.cost}


def schedule_objective(env, x):
    """Objective of a given sell schedule x (length n) in env."""
    env.reset()
    for k in range(env.n):
        a = 1.0 if env.I <= 0 else min(max(x[k] / env.I, 0.0), 1.0)
        env.step([a])
    return env.cost
