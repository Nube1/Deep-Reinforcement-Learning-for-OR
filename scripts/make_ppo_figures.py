"""Figures and table for the PPO experiment, read from results/ppo_eval_seed*.npz.

Usage:  python scripts/make_ppo_figures.py
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from execdrl.env import ExecutionEnv  # noqa: E402
from execdrl.model import ac_inventory, ACParams  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, RED, GREEN, AMBER, GREY = "#1f3b73", "#c0392b", "#1e8449", "#d68910", "#7f8c8d"
files = sorted(glob.glob("results/ppo_eval_seed*.npz"))
runs = [np.load(f) for f in files]
seeds = [int(f.split("seed")[1].split(".")[0]) for f in files]
summ = [json.load(open(f"results/ppo_summary_seed{s}.json")) for s in seeds]


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# learning curves (held-out objective at checkpoints)
fig, ax = plt.subplots(figsize=(6.5, 4))
for r, s in zip(runs, seeds):
    ax.errorbar(r["ckpt_steps"], r["ckpt_obj"], yerr=2 * r["ckpt_obj_se"], fmt="-", lw=1.2, label=f"PPO seed {s}")
for name, col in [("TWAP", GREY), ("AC", NAVY), ("AC-adaptive", GREEN)]:
    ax.axhline(runs[0][f"{name}_obj"].mean(), color=col, ls="--", label=name)
ax.set_yscale("log")
ax.set(xlabel="Training steps", ylabel="Mean objective on held-out paths (log)", title="PPO learning curves")
ax.legend(fontsize=8)
save(fig, "fig_ppo_learning")

# mean trajectories
r = runs[0]
tt = np.linspace(0, 1, r["PPO_traj"].shape[1])
p = ACParams()
fig, ax = plt.subplots(figsize=(6.5, 4))
for name, col in [("PPO", RED), ("AC-adaptive", GREEN), ("TWAP", GREY)]:
    tr = r[f"{name}_traj"]
    ax.plot(tt, tr.mean(0), color=col, label=f"{name} (mean)")
    ax.fill_between(tt, *np.percentile(tr, [5, 95], axis=0), color=col, alpha=0.15)
ax.plot(tt, ac_inventory(tt, p.Q, p.kappa), "k--", lw=1.2, label="AC closed form")
ax.set(xlabel="$t/T$", ylabel="Inventory", title="Inventory paths on held-out scenarios (5-95% bands)")
ax.legend(fontsize=8)
save(fig, "fig_ppo_trajectories")

# policy map: fraction sold as a function of time and volatility, at the AC inventory level
model = PPO.load(f"results/ppo_seed{seeds[0]}")
env = ExecutionEnv(n_paths=10, seed=1)
ks = np.arange(env.n - 1)
vols = np.linspace(0.4, 1.8, 30)
grid = np.zeros((len(vols), len(ks)))
for i, sv in enumerate(vols):
    for j, k in enumerate(ks):
        I = ac_inventory(k / env.n, p.Q, p.kappa)
        a, _ = model.predict(np.array([I / p.Q, k / env.n, sv], dtype=np.float32), deterministic=True)
        grid[i, j] = float(np.clip(a[0], 0, 1))
fig, ax = plt.subplots(figsize=(6.5, 4))
im = ax.imshow(grid, origin="lower", aspect="auto", extent=[0, (env.n - 1) / env.n, vols[0], vols[-1]], cmap="viridis")
plt.colorbar(im, ax=ax, label="Fraction of inventory sold this step")
ax.set(xlabel="$t/T$", ylabel=r"$\sigma_t/\bar\sigma$", title="Learned PPO policy (inventory on the AC path)")
save(fig, "fig_ppo_policy")
corr = float(np.corrcoef(np.repeat(vols, len(ks)), grid.ravel())[0, 1])

# table
rows = {}
for name in ["TWAP", "AC", "AC-adaptive", "PPO"]:
    m = [s["methods"][name] for s in summ]
    rows[name] = {k: [float(x[k]) for x in m] for k in ["mean_IS_bps", "std_IS_bps", "mean_objective", "se_objective", "avg_inventory_pct"]}
    if name != "PPO":
        rows[name]["ppo_minus"] = [x["ppo_minus_this_objective"] for x in m]
out = {"seeds": seeds, "table": rows, "policy_vol_correlation": corr}
with open("results/ppo_table.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
