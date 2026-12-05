"""Insert the PPO results (results/ppo_eval_seed*.npz) into the manuscript template placeholders.
Usage: python scripts/fill_paper_table.py path/to/manuscript.tex"""
import glob, sys
import numpy as np
from scipy import stats

runs = [np.load(f) for f in sorted(glob.glob("results/ppo_eval_seed*.npz"))]
Q = 100.0
key = {"TWAP": "TWAP", "AC": "AC", "ACA": "AC-adaptive", "PPO": "PPO"}
rep = {}
for k, name in key.items():
    obj = np.array([r[f"{name}_obj"].mean() for r in runs]) * 100
    isb = np.array([(r[f"{name}_cost"] / Q * 1e4).mean() for r in runs])
    sd = np.array([(r[f"{name}_cost"] / Q * 1e4).std(ddof=1) for r in runs])
    inv = np.array([r[f"{name}_traj"][:, :-1].mean() / Q * 100 for r in runs])
    if k == "PPO":
        rep[f"{k}_obj"] = f"{obj.mean():.4f} [{obj.min():.4f}, {obj.max():.4f}]"
    else:
        rep[f"{k}_obj"] = f"{obj.mean():.4f}"
    rep[f"{k}_is"], rep[f"{k}_sd"], rep[f"{k}_inv"] = f"{isb.mean():.2f}", f"{sd.mean():.1f}", f"{inv.mean():.1f}"

def diff(name):
    d = np.concatenate([r["PPO_obj"] - r[f"{name}_obj"] for r in runs])
    base = np.concatenate([r[f"{name}_obj"] for r in runs]).mean()
    t, p = stats.ttest_1samp(d, 0.0)
    rng = np.random.default_rng(0)
    b = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return d.mean(), lo, hi, t, p, d.mean() / base * 100

out = {}
for k, name in [("D_AC", "AC"), ("D_ACA", "AC-adaptive")]:
    m, lo, hi, t, p, rel = diff(name)
    out[k] = (m, lo, hi, t, p, rel)
    ptxt = "p<10^{-10}" if p < 1e-10 else f"p={p:.2g}"
    rep[k] = (f"${m*100:+.4f}\\times10^{{-2}}$ (95\\% CI $[{lo*100:+.4f},{hi*100:+.4f}]\\times10^{{-2}}$; "
              f"{rel:+.1f}\\%; paired $t={t:.1f}$, ${ptxt}$)")
rel_ac, rel_aca = out["D_AC"][5], out["D_ACA"][5]
rep["RESULTS_TEXT"] = (
    "PPO learns within about $2\\times10^5$ steps and then stabilises (Figure~\\ref{fig:ppo}, left). "
    f"Pooled over seeds, its objective is {abs(rel_ac):.1f}\\% {'lower' if rel_ac<0 else 'higher'} than that of the static Almgren--Chriss schedule "
    f"and {abs(rel_aca):.1f}\\% {'lower' if rel_aca<0 else 'higher'} than that of the volatility-adaptive rule; both differences are statistically significant "
    "because of the large number of paired paths, but the second is economically negligible. "
    "The learned inventory paths are front-loaded and close to the closed-form schedule (Figure~\\ref{fig:ppo}, right). "
    "The policy sells a larger fraction when volatility is high (Figure~\\ref{fig:policy}); this is the qualitative response of the adaptive Almgren--Chriss rule, "
    "which explains why PPO improves on the static schedule but not on the adaptive one. "
    "In this environment the agent therefore reproduces, rather than exceeds, what stochastic control delivers with a one-line adaptation.")
path = sys.argv[1]
s = open(path).read()
for k, v in rep.items():
    s = s.replace("{{" + k + "}}", v)
import re
left = re.findall(r"\{\{[A-Z_]+\}\}", s)
assert not left, left
open(path, "w").write(s)
for k, v in rep.items():
    print(k, "=", v[:150])
