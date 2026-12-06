"""Write Paper B's subsection on learning dynamics (B4) and robustness (B5) from
results/ppo_multiagent_*.json and results/ppo_game_N*_g*.json (whatever exists).

Usage: python scripts/make_paperB_learning_section.py papers/B
"""
import glob
import json
import re
import sys

import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "."
runs = {}
for f in sorted(glob.glob("results/ppo_multiagent_N*_seed*.json")):
    m = re.search(r"_N(\d+)_seed(\d+)", f)
    runs.setdefault(int(m.group(1)), []).append(json.load(open(f)))
grid = {}
for f in sorted(glob.glob("results/ppo_game_N*_g*.json")):
    m = re.search(r"_N(\d+)_g([0-9.e-]+)\.json", f)
    grid[(int(m.group(1)), float(m.group(2)))] = json.load(open(f))["nash"]["summary"]

tex = ""
if runs:
    N0 = 5 if 5 in runs else sorted(runs)[0]
    R = runs[N0]
    cfg = R[0]["config"]
    K = cfg["rounds"]
    e0 = R[0]["ppo_dynamics"][0]["exploitability_pct"]
    fin = [r["ppo_dynamics"][-1] for r in R]
    ref_fin = R[0]["exact_br_dynamics"][-1]
    rows = []
    for N in sorted(runs):
        for r in runs[N]:
            d = r["ppo_dynamics"]
            rows.append(f"{N} & {r['config']['seed']} & {d[0]['exploitability_pct']:.2f} & {d[min(2, len(d)-1)]['exploitability_pct']:.3f} & "
                        f"{d[-1]['exploitability_pct']:.3f} & {d[-1]['sup_to_nash']:.2f} & {r['exact_br_dynamics'][-1]['exploitability_pct']:.2g} \\\\")
    tex += f"""
\\subsection{{Do learners reach the equilibrium?}}\\label{{sec:drl_dynamics}}
Section~\\ref{{sec:drl_game}} shows that PPO can best-respond to fixed opponents. Whether a population of learners reaches the equilibrium is a different question. We study the simplest symmetric learning dynamics (experiment B4). All $N$ traders share a schedule $x^{{(m)}}$, starting from the stand-alone Almgren--Chriss schedule, that is, from traders who ignore the game. In round $m$, a PPO agent, warm-started from round $m-1$, learns a best response to $N-1$ opponents playing $x^{{(m)}}$, and the population moves part of the way towards it, $x^{{(m+1)}}=(1-\\alpha)x^{{(m)}}+\\alpha x^{{\\rm PPO}}$, with $\\alpha={cfg['alpha']}$. This is fictitious play with a learned best response. Training uses $3\\times10^5$ steps in the first round and ${cfg['steps']/1e5:g}\\times10^5$ in each later round. We measure the distance to the equilibrium by the exploitability $J(x^{{(m)}};x^{{(m)}})/J(\\mathrm{{BR}};x^{{(m)}})-1$, the relative gain available to a trader who deviates optimally, and run the same dynamics with the exact best response as a reference.

With $N={N0}$ the exploitability falls from {e0:.1f}\\% at the start to {np.mean([f['exploitability_pct'] for f in fin]):.2f}\\% after {K} rounds (mean over {len(R)} seed{'s' if len(R) > 1 else ''}), and the population schedule ends within {np.mean([f['sup_to_nash'] for f in fin]):.1f} contracts of the Nash schedule (Table~\\ref{{tab:dynamics}}, Figure~\\ref{{fig:dynamics}}). The exact-best-response dynamics reach {ref_fin['exploitability_pct']:.2g}\\% in the same number of rounds. The learned dynamics track the exact ones in the first rounds and then level off, while the exact dynamics keep converging. Because each round moves only part of the way, errors of individual learned best responses are averaged, and the residual exploitability is smaller than the single best-response gaps of Table~\\ref{{tab:ppo_game}}. In this game, then, a population of PPO learners moves from the naive schedule to an approximate equilibrium in a few rounds; the remaining distance is learning error, not a failure of the dynamics.

\\begin{{table}}[t]
\\centering
\\caption{{Experiment B4: PPO fictitious play in the permanent-impact game ($\\gamma=10^{{-6}}$, $n=50$, $\\alpha={cfg['alpha']}$). Exploitability (\\%) at the start, after two rounds and at the end; sup-distance of the final population schedule from the Nash schedule (contracts); last column: exploitability of the exact-best-response dynamics after the same number of rounds.}}
\\label{{tab:dynamics}}
\\small
\\begin{{tabular}}{{rrrrrrr}}
\\toprule
$N$ & Seed & Start & Round 2 & Final & $\\sup|I-I^{{\\rm Nash}}|$ & Exact BR \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\textwidth]{{fig_ppo_multiagent_N{N0}_seed{R[0]['config']['seed']}}}
\\caption{{Experiment B4, $N={N0}$. Left: exploitability by round under PPO and exact best-response dynamics. Right: the population schedule after the last round, the Nash equilibrium and the starting Almgren--Chriss schedule.}}
\\label{{fig:dynamics}}
\\end{{figure}}
"""
if grid:
    Ns = sorted({k[0] for k in grid}); gs = sorted({k[1] for k in grid})
    head = " & ".join(f"$\\gamma={g:g}$" for g in gs)
    rows = []
    for N in Ns:
        cells = []
        for g in gs:
            s = grid.get((N, g))
            cells.append("--" if s is None else f"{s['ppo_gap_mean_pct']:.2f} ({s['ac_gap_pct']:.1f})")
        rows.append(f"{N} & " + " & ".join(cells) + " \\\\")
    worst = max(s["ppo_gap_max_pct"] for s in grid.values())
    tex += f"""
\\paragraph{{Robustness (experiment B5)}} Table~\\ref{{tab:grid}} repeats the best-response experiment against Nash opponents for $N\\in\\{{{','.join(map(str, Ns))}\\}}$ and $\\gamma\\in\\{{{','.join(f'{g:g}' for g in gs)}\\}}$. The largest gap to the exact best response across all configurations and seeds is {worst:.2f}\\%, while ignoring the game costs between {min(s['ac_gap_pct'] for s in grid.values()):.1f}\\% and {max(s['ac_gap_pct'] for s in grid.values()):.1f}\\%.

\\begin{{table}}[t]
\\centering
\\caption{{Experiment B5: PPO's gap to the exact best response against Nash opponents (\\%, mean over three seeds); in brackets, the gap of the Almgren--Chriss schedule.}}
\\label{{tab:grid}}
\\small
\\begin{{tabular}}{{r{'c' * len(gs)}}}
\\toprule
$N$ & {head} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
open(f"{out}/learning_dynamics.tex", "w").write(tex)
print(f"wrote {out}/learning_dynamics.tex: {len(runs)} N values in B4, {len(grid)} grid cells in B5")
