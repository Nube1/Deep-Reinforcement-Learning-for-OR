"""Train PPO on the Heston execution environment and evaluate it against benchmarks.

Everything written to results/ is computed here; nothing is typed in by hand.
Usage:  python scripts/train_ppo.py [--steps 300000] [--seed 0]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.env import (ExecutionEnv, ac_adaptive_policy, ac_static_policy,  # noqa: E402
                         run_policy, twap_policy)

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300_000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-eval", type=int, default=2000)
ap.add_argument("--checkpoints", type=int, default=10)
args = ap.parse_args()

os.makedirs("results", exist_ok=True)
train_env = ExecutionEnv(seed=args.seed)                 # training paths
test_env = ExecutionEnv(n_paths=args.n_eval, seed=10_000 + args.seed)  # held-out paths
test_paths = range(args.n_eval)


class EpisodeLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards, self._cur = [], 0.0

    def _on_step(self):
        self._cur += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.rewards.append(self._cur)
            self._cur = 0.0
        return True


model = PPO("MlpPolicy", train_env, seed=args.seed, verbose=0, learning_rate=3e-4,
            n_steps=2048, batch_size=256, n_epochs=10, gamma=1.0, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64]))
log = EpisodeLog()

# objective of the benchmarks on the held-out paths (common random numbers)
bench = {}
for name, pol in [("TWAP", twap_policy), ("AC", ac_static_policy), ("AC-adaptive", ac_adaptive_policy)]:
    c, o, tr = run_policy(test_env, pol, test_paths)
    bench[name] = dict(cost=c, obj=o, traj=tr)

ckpt_steps, ckpt_obj, ckpt_obj_se = [], [], []
per = args.steps // args.checkpoints
t0 = time.time()
for i in range(args.checkpoints):
    model.learn(total_timesteps=per, callback=log, reset_num_timesteps=(i == 0))
    _, o, _ = run_policy(test_env, model, range(min(500, args.n_eval)))
    ckpt_steps.append((i + 1) * per)
    ckpt_obj.append(float(o.mean()))
    ckpt_obj_se.append(float(o.std() / np.sqrt(len(o))))
    print(f"step {(i + 1) * per:>8d}  objective {o.mean():.5f}  ({time.time() - t0:.0f}s)", flush=True)

model.save(f"results/ppo_seed{args.seed}")
c, o, tr = run_policy(test_env, model, test_paths)
bench["PPO"] = dict(cost=c, obj=o, traj=tr)

Q = test_env.ac.Q
summary = {"steps": args.steps, "seed": args.seed, "n_eval": args.n_eval, "methods": {}}
for name, d in bench.items():
    is_bps = d["cost"] / Q * 1e4
    summary["methods"][name] = {
        "mean_IS_bps": float(is_bps.mean()), "std_IS_bps": float(is_bps.std(ddof=1)),
        "mean_objective": float(d["obj"].mean()), "se_objective": float(d["obj"].std(ddof=1) / np.sqrt(len(d["obj"]))),
        "avg_inventory_pct": float(d["traj"][:, :-1].mean() / Q * 100),
    }

# paired comparison of the per-path objective (lower is better).  diff = PPO - benchmark
for name in ["TWAP", "AC", "AC-adaptive"]:
    diff = bench["PPO"]["obj"] - bench[name]["obj"]
    tstat, p = stats.ttest_rel(bench["PPO"]["obj"], bench[name]["obj"])
    rng = np.random.default_rng(0)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
    summary["methods"][name]["ppo_minus_this_objective"] = {
        "mean": float(diff.mean()), "t": float(tstat), "p": float(p),
        "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
        "cohens_d_paired": float(diff.mean() / diff.std(ddof=1)),
    }

np.savez(f"results/ppo_eval_seed{args.seed}.npz", ckpt_steps=ckpt_steps, ckpt_obj=ckpt_obj,
         ckpt_obj_se=ckpt_obj_se, train_rewards=np.array(log.rewards),
         **{f"{k}_{f}": v[f] for k, v in bench.items() for f in ("cost", "obj", "traj")})
with open(f"results/ppo_summary_seed{args.seed}.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
