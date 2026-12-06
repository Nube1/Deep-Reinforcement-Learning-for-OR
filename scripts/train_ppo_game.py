"""PPO as a best-responder in the permanent-impact game (Section 5 benchmark).

Two scenarios, N = 5, gamma = 1e-6, n = 50 steps:
  nash : the 4 opponents play the exact discrete Nash schedule.  Its exact best
         response is the Nash schedule itself, so a learner that best-responds
         well must recover the equilibrium (a test of the Nash property).
  ac   : the opponents play the stand-alone Almgren-Chriss schedule, ignoring
         the game.  The best response exploits them.
Benchmarks: exact discrete best response restricted to sales (x >= 0, the
action space of the agent), the Nash schedule, AC and TWAP.

Usage: python scripts/train_ppo_game.py [--steps 300000] [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import ACParams, ac_inventory, perm_discrete_nash  # noqa: E402
from execdrl.game_env import GameEnv, schedule_objective  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300_000)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--N", type=int, default=5)
ap.add_argument("--gamma", type=float, default=1e-6)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--scenarios", nargs="+", default=["nash", "ac"], choices=["nash", "ac"])
ap.add_argument("--tag", default="", help="suffix for output files (grid runs)")
ap.add_argument("--action", default="clip", choices=["clip", "sigmoid"], help="action parametrisation of GameEnv")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

p = ACParams()
n, N, g = args.n, args.N, args.gamma
t = np.linspace(0, 1, n + 1)
x_nash = -np.diff(perm_discrete_nash(n, p.Q, p.eta, g, p.lam, p.sigma, N)[1])
x_ac = -np.diff(ac_inventory(t, p.Q, p.kappa))
x_twap = np.full(n, p.Q / n)


def constrained_br(env):
    """Exact best response over sell-only schedules (convex QP, SLSQP)."""
    dt = env.dt
    L = np.tril(np.ones((n, n)), -1)
    U = np.tril(np.ones((n, n)))
    H = 2 * env.eta / dt * np.eye(n) + env.gamma * (L + L.T) + 2 * env.lam * env.sigma ** 2 * dt * U.T @ U
    gv = env.gamma * env.Ycum - 2 * env.lam * env.sigma ** 2 * dt * env.Q * U.T @ np.ones(n)
    f = lambda x: 0.5 * x @ H @ x + gv @ x
    r = minimize(f, np.full(n, env.Q / n), jac=lambda x: H @ x + gv, method="SLSQP",
                 bounds=[(0, None)] * n, constraints=[{"type": "eq", "fun": lambda x: x.sum() - env.Q}],
                 options={"maxiter": 1000, "ftol": 1e-15})
    return r.x


def rollout(env, model):
    obs, _ = env.reset()
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(a)
    return env.cost, np.array(env.traj)


out, trajs = {}, {}
for scen, x_opp in [(s_, {"nash": x_nash, "ac": x_ac}[s_]) for s_ in args.scenarios]:
    others = (N - 1) * x_opp
    env = GameEnv(others, p.Q, p.eta, g, p.lam, p.sigma, action=args.action)
    x_br = constrained_br(env)
    bench = {"best_response": schedule_objective(env, x_br), "nash": schedule_objective(env, x_nash),
             "ac": schedule_objective(env, x_ac), "twap": schedule_objective(env, x_twap)}
    env.scale = bench["ac"] / n
    ev = GameEnv(others, p.Q, p.eta, g, p.lam, p.sigma, scale=env.scale, action=args.action)   # separate env for evaluation
    I_br = p.Q - np.concatenate([[0.0], np.cumsum(x_br)])
    res = {"benchmarks": bench, "ppo": {}}
    trajs[scen] = {"br": I_br, "ac": ac_inventory(t, p.Q, p.kappa), "ppo": []}
    for seed in args.seeds:
        model = PPO("MlpPolicy", env, seed=seed, verbose=0, learning_rate=3e-4, n_steps=2048, batch_size=256,
                    n_epochs=10, gamma=1.0, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[64, 64]))
        curve = []
        for i in range(10):
            model.learn(total_timesteps=args.steps // 10, reset_num_timesteps=(i == 0))
            curve.append(rollout(ev, model)[0])
        obj, I = rollout(ev, model)
        res["ppo"][str(seed)] = dict(objective=obj, gap_to_br_pct=100 * (obj / bench["best_response"] - 1),
                                     sup_dist_to_br=float(np.abs(I - I_br).max()), curve=curve)
        trajs[scen]["ppo"].append(I)
        print(scen, seed, f"PPO {obj:.6f}  BR {bench['best_response']:.6f}  gap {res['ppo'][str(seed)]['gap_to_br_pct']:.2f}%  "
              f"sup|I-I_BR| {res['ppo'][str(seed)]['sup_dist_to_br']:.2f}", flush=True)
    gaps = [v["gap_to_br_pct"] for v in res["ppo"].values()]
    res["summary"] = dict(ppo_gap_mean_pct=float(np.mean(gaps)), ppo_gap_max_pct=float(np.max(gaps)),
                          ac_gap_pct=100 * (bench["ac"] / bench["best_response"] - 1),
                          nash_gap_pct=100 * (bench["nash"] / bench["best_response"] - 1),
                          twap_gap_pct=100 * (bench["twap"] / bench["best_response"] - 1),
                          br_minus_nash_sup=float(np.abs(I_br - perm_discrete_nash(n, p.Q, p.eta, g, p.lam, p.sigma, N)[1]).max()))
    out[scen] = res
out["config"] = dict(N=N, gamma=g, n=n, steps=args.steps, seeds=args.seeds)
out["experiment_id"] = "B3" if not args.tag else "B5"
json.dump(out, open(f"results/ppo_game{args.tag}.json", "w"), indent=2)
if set(args.scenarios) != {"nash", "ac"}:
    print(json.dumps({k: v["summary"] for k, v in out.items() if k in ("nash", "ac")}, indent=2))
    sys.exit(0)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a_, scen, title in [(ax[0], "nash", "Opponents play Nash"), (ax[1], "ac", "Opponents play Almgren-Chriss")]:
    a_.plot(t, trajs[scen]["ac"], color="#7f8c8d", ls=":", label="Almgren-Chriss (ignores game)")
    a_.plot(t, trajs[scen]["br"], color="#1f3b73", lw=2.2, label="Exact best response" + (" = Nash" if scen == "nash" else ""))
    for i, I in enumerate(trajs[scen]["ppo"]):
        a_.plot(t, I, color="#c0392b", lw=1, ls="--", label="PPO (3 seeds)" if i == 0 else None)
    a_.set(xlabel="$t/T$", ylabel="Inventory", title=f"{title}, N={N}")
    a_.legend(fontsize=8)
fig.savefig(f"figures/fig_ppo_game{args.tag}.png", dpi=200, bbox_inches="tight")
fig.savefig(f"figures/fig_ppo_game{args.tag}.pdf", bbox_inches="tight")
print(json.dumps({k: v["summary"] for k, v in out.items() if k in ("nash", "ac")}, indent=2))
