"""Paper B, experiment B4: do learners reach the equilibrium?  (PPO fictitious play)

Symmetric learning dynamics in the permanent-impact game.  All N traders share a
schedule x^(m).  In round m a PPO agent (warm-started from round m-1) learns a best
response to N-1 opponents playing x^(m); the population then moves part of the way
towards it:  x^(m+1) = (1 - alpha) x^(m) + alpha x_PPO.  Round 0 starts from the
stand-alone Almgren-Chriss schedule, i.e. from traders who ignore the game.

Reported each round: sup distance of x^(m) to the discrete Nash equilibrium and the
exploitability  J(BR; x^(m)) vs J(x^(m); x^(m)), i.e. how much a trader could gain by
deviating (relative, %).  The same dynamics with the exact best response are run
as a reference, so learning error and dynamics are separated.

Usage: python scripts/ppo_multiagent.py [--rounds 8] [--steps 100000] [--seed 0]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.model import ACParams, ac_inventory, perm_best_response, perm_discrete_nash  # noqa: E402
from execdrl.game_env import GameEnv, schedule_objective  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=5)
ap.add_argument("--gamma", type=float, default=1e-6)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--steps", type=int, default=100_000, help="PPO steps per round")
ap.add_argument("--first-steps", type=int, default=300_000, help="PPO steps in round 0")
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

p = ACParams()
n, N, g = args.n, args.N, args.gamma
t = np.linspace(0, 1, n + 1)
I_nash = perm_discrete_nash(n, p.Q, p.eta, g, p.lam, p.sigma, N)[1]
x0 = -np.diff(ac_inventory(t, p.Q, p.kappa))


def exploitability(x):
    env = GameEnv((N - 1) * x, p.Q, p.eta, g, p.lam, p.sigma)
    Ibr = perm_best_response(t, p.Q, p.eta, g, p.lam, p.sigma, (N - 1) * x)
    xb = np.clip(-np.diff(Ibr), 0, None); xb *= p.Q / xb.sum()
    J_own, J_br = schedule_objective(env, x), schedule_objective(env, xb)
    return 100 * (J_own / J_br - 1)


def sup_nash(x):
    return float(np.abs(p.Q - np.concatenate([[0.0], np.cumsum(x)]) - I_nash).max())


# reference: same dynamics with the exact best response
xe, ref = x0.copy(), []
for m in range(args.rounds + 1):
    ref.append(dict(round=m, sup_to_nash=sup_nash(xe), exploitability_pct=exploitability(xe)))
    Ib = perm_best_response(t, p.Q, p.eta, g, p.lam, p.sigma, (N - 1) * xe)
    xe = (1 - args.alpha) * xe + args.alpha * (-np.diff(Ib))

x, hist, model = x0.copy(), [], None
for m in range(args.rounds + 1):
    hist.append(dict(round=m, sup_to_nash=sup_nash(x), exploitability_pct=exploitability(x)))
    print(f"round {m}: sup|I - I_Nash| = {hist[-1]['sup_to_nash']:.2f}  exploitability = {hist[-1]['exploitability_pct']:.3f}%"
          f"   (exact-BR dynamics: {ref[m]['sup_to_nash']:.2f}, {ref[m]['exploitability_pct']:.3f}%)", flush=True)
    if m == args.rounds:
        break
    env = GameEnv((N - 1) * x, p.Q, p.eta, g, p.lam, p.sigma)
    env.scale = schedule_objective(GameEnv((N - 1) * x, p.Q, p.eta, g, p.lam, p.sigma), x) / n
    if model is None:
        model = PPO("MlpPolicy", env, seed=args.seed, verbose=0, learning_rate=3e-4, n_steps=2048, batch_size=256,
                    n_epochs=10, gamma=1.0, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[64, 64]))
        model.learn(total_timesteps=args.first_steps)
    else:
        model.set_env(env)
        model.learn(total_timesteps=args.steps, reset_num_timesteps=False)
    ev = GameEnv((N - 1) * x, p.Q, p.eta, g, p.lam, p.sigma)
    obs, _ = ev.reset()
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = ev.step(a)
    x_ppo = -np.diff(np.array(ev.traj))
    x = (1 - args.alpha) * x + args.alpha * x_ppo

res = dict(experiment_id="B4", config=vars(args), ppo_dynamics=hist, exact_br_dynamics=ref,
           final_inventory=(p.Q - np.concatenate([[0.0], np.cumsum(x)])).tolist(), nash_inventory=I_nash.tolist())
tag = args.tag or f"_N{N}_seed{args.seed}"
json.dump(res, open(f"results/ppo_multiagent{tag}.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
r = [h["round"] for h in hist]
ax[0].semilogy(r, [max(h["exploitability_pct"], 1e-4) for h in hist], "o-", color="#c0392b", label="PPO dynamics")
ax[0].semilogy(r, [max(h["exploitability_pct"], 1e-4) for h in ref], "s--", color="#1f3b73", label="Exact best-response dynamics")
ax[0].set(xlabel="Round", ylabel="Exploitability (%)", title=f"Learning dynamics, N={N}, $\\alpha$={args.alpha}")
ax[0].legend()
ax[1].plot(t, ac_inventory(t, p.Q, p.kappa), ":", color="#7f8c8d", label="Round 0 (Almgren-Chriss)")
ax[1].plot(t, I_nash, color="#1f3b73", lw=2.2, label="Nash equilibrium")
ax[1].plot(t, res["final_inventory"], "--", color="#c0392b", label=f"After {args.rounds} PPO rounds")
ax[1].set(xlabel="$t/T$", ylabel="Inventory per trader", title="Population schedule")
ax[1].legend()
fig.savefig(f"figures/fig_ppo_multiagent{tag}.png", dpi=200, bbox_inches="tight")
fig.savefig(f"figures/fig_ppo_multiagent{tag}.pdf", bbox_inches="tight")
