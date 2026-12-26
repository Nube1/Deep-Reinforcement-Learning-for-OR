"""Write the supplementary material of both papers from the committed results.

Produces papers/A/supplement.tex and papers/B/supplement.tex (stand-alone, anonymous: no
author names or repository links, so they can be submitted for double-anonymised review).
Every number comes from results/.  Usage: python scripts/make_supplements.py
"""
import glob
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

PRE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,longtable,float}
\usepackage[hidelinks]{hyperref}
\graphicspath{{figures/}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thesection}{S\arabic{section}}
\begin{document}
\begin{center}
{\Large\bfseries Supplementary material}\\[4pt]
{\large %s}
\end{center}
\noindent This supplement reports additional tables and figures. Every number is produced by the code accompanying the paper; experiment identifiers refer to its registry of experiments. Section, equation and table references without the prefix S refer to the main paper.
"""
END = "\n\\end{document}\n"


def labels(paper):
    """Section/theorem numbers from the compiled main paper (papers/<X>/main.aux)."""
    try:
        aux = open(f"papers/{paper}/main.aux").read()
    except FileNotFoundError:
        raise SystemExit(f"build papers/{paper} first (make pdf{paper}): section numbers come from main.aux")
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def ci(x, d=2):
    return f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"


def table(caption, label, cols, header, rows, size=r"\small"):
    return (f"\n\\begin{{table}}[H]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def fig(name, caption, label, width=r"\textwidth"):
    return (f"\n\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width={width}]{{{name}}}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n\\end{{figure}}\n")


def eta_tex(e):
    m, ex = f"{float(e):.1e}".split("e")
    return f"${m}\\times10^{{{int(ex)}}}$"


# ============================================================== Paper A
def paper_a():
    s = PRE % "Fat Tails in the Cost of Optimal Execution: Stochastic Volatility, Tail Risk and Intraday Evidence"
    b5, b1 = json.load(open("results/backtest_summary_5m.json")), json.load(open("results/backtest_summary_1m.json"))

    s += "\n\\section{Sample and results by contract (experiment A2)}\n"
    rows = []
    for iv, b in [("5m", b5), ("1m", b1)]:
        for sym, v in b["instruments"].items():
            rows.append(f"{sym} & {iv} & {v['first_day']} & {v['last_day']} & {v['n_days']} & {v['n_windows']} & {1e4*v['sigma_bar']:.1f} & "
                        f"{ci(v['kurtosis_unconditional'])} & {ci(v['kurtosis_exante'])} & {ci(v['kurtosis_expost'])} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    s += table("Yahoo Finance sample by contract and bar size, 30-minute windows. $\\bar\\sigma$: average 30-minute volatility on the estimation half (bps). Excess kurtosis of the Almgren--Chriss price-risk term with 95\\% bootstrap intervals, scaled by long-run, ex-ante and realized volatility.",
               "tab:s_contracts", "llllrrrccc", "Contract & Bars & First & Last & Days & Windows & $\\bar\\sigma$ & Long-run & Ex-ante & Realized", rows, r"\scriptsize\setlength{\tabcolsep}{3pt}")
    rows = []
    for iv, b in [("5m", b5), ("1m", b1)]:
        for e, v in b["pooled"]["strategy_diff_bps"].items():
            rows.append(f"{iv} & {eta_tex(e)} & {v['TWAP']['mean']:+.3f} ({v['TWAP']['p']:.3f}) & {v['AC-adaptive']['mean']:+.3f} ({v['AC-adaptive']['p']:.3f}) & {v['TWAP']['n']} \\\\")
    s += table("Out-of-sample shortfall differences relative to static Almgren--Chriss under assumed linear impact $\\eta$ (bps; paired $t$-test $p$-values in brackets), pooled over contracts.",
               "tab:s_linear", "llccr", "Bars & $\\eta$ & TWAP $-$ AC & AC-adaptive $-$ AC & Windows", rows)
    td = b5["pooled"]["tail_diagnostics"]
    s += (f"\nTail diagnostics, 5-minute bars: the 1\\% most extreme windows carry {100*td['share_fourth_moment_top1pct']:.0f}\\% of the fourth moment; "
          f"their realized variance is a median {td['median_rv_over_exante_top1pct']:.1f} times its ex-ante estimate (maximum {td['max_rv_over_exante']:.0f}); "
          f"without them the ex-ante-scaled excess kurtosis is {td['kurtosis_exante_without_top1pct']:.2f}. "
          f"The ratio of $\\mathrm{{CVaR}}_\\alpha$ to that of a variance-matched Gaussian is "
          + ", ".join(f"{v:.2f} at $\\alpha={k}$" for k, v in b5['pooled']['cvar_ratio_vs_gaussian'].items()) + ".\n")
    s += fig("fig_backtest_1m", "Experiment A2 with 1-minute bars: Q--Q plot of the pooled price-risk term and excess kurtosis by contract.", "fig:s_1m")

    s += "\n\\section{Horizon, time of day and jumps (experiments A4--A6)}\n"
    rows = []
    for w in ["15", "60"]:
        b = json.load(open(f"results/backtest_summary_5m_w{w}.json"))
        for sym, v in b["instruments"].items():
            rows.append(f"{w} & {sym} & {v['n_windows']} & {ci(v['kurtosis_unconditional'])} & {ci(v['kurtosis_exante'])} \\\\")
        rows.append("\\midrule")
    s += table("Experiment A4 by contract: excess kurtosis for 15- and 60-minute windows (5-minute bars).",
               "tab:s_horizon", "llrcc", "$h$ (min) & Contract & Windows & Long-run & Ex-ante", rows[:-1])
    r = json.load(open("results/paperA_robustness.json"))
    rows = [f"{k} & {v['n']} & {ci(v['ex_ante'])} & {ci(v['long_run'])} & {v['median_burst']:.2f} \\\\" for k, v in sorted(r["A5_time_of_day"].items())]
    s += table("Experiment A5: excess kurtosis by window start (New York time, 30-minute windows, 5-minute bars, all contracts), and the median ratio of realized to ex-ante variance.",
               "tab:s_tod", "lrccr", "Start & Windows & Ex-ante & Long-run & Realized/ex-ante", rows)
    J = r["A6_jumps"]
    rows = [f"{k} & {100*v['share_windows_with_jump']:.1f} & {100*v['jump_share_of_variance']:.1f} \\\\" for k, v in J["by_instrument"].items()]
    rows.append(f"\\midrule\nPooled & {100*J['share_windows_with_jump']:.1f} & {100*J['jump_share_of_variance']:.1f} \\\\")
    s += table("Experiment A6 by contract (1-minute bars): share of 30-minute windows with a jump detected by the Huang--Tauchen ratio test at the 1\\% level, and jump share of total realized variance.",
               "tab:s_jumps", "lrr", "Contract & Windows with jump (\\%) & Jump variance (\\%)", rows)
    rows = [f"{h} & {v['nu']:.2f} & " + " & ".join(f"{v['predicted'][w]:.2f}" for w in ["15", "30", "60"]) + " \\\\" for h, v in r["A4_rough_fit"].items()]
    s += table("Rough volatility (RFSV, $V_0$ fixed) fitted to the 30-minute ex-ante excess kurtosis: fitted $\\nu$ (time in years) and implied excess kurtosis by horizon.",
               "tab:s_rough", "rrrrr", "$H$ & $\\nu$ & 15 min & 30 min & 60 min", rows)
    s += fig("fig_backtest_5m_w15", "Experiment A4, 15-minute windows.", "fig:s_w15")
    s += fig("fig_backtest_5m_w60", "Experiment A4, 60-minute windows.", "fig:s_w60")

    X = json.load(open("results/paperA_identification.json"))
    s += "\n\\section{Fitted Heston model and scheduled announcements (experiments A8, A9)}\n"
    rows = []
    for smp, lab in (("short", "2 months"), ("long", "7 years")):
        for k, e in X["A8_heston_estimated"][smp].items():
            f = lambda c, q: f"{e[c][q][0]:.1f}"
            rows.append(f"{lab} & {k.replace('pooled_ex_CL', 'All but CL').replace('pooled', 'All')} & {e['data']['long_run']:.1f} & {e['data']['ex_ante']:.1f} & "
                        + " & ".join(f"{e[c]['half_life_days']:.2f} & {e[c]['cv2']:.2f} & {f(c, 'long_run')} & {f(c, 'ex_ante')}" for c in ("trading", "calendar")) + " \\\\")
        rows.append("\\midrule")
    s += table("Experiment A8 by contract: excess kurtosis in the data (long-run and ex-ante scaling) and under the fitted Heston model, with the half-life of variance (days) and its squared coefficient of variation. First block of four columns: variance moves in trading hours only; second block: in calendar time.",
               "tab:s_fit", "llrrrrrrrrrr", "Sample & Contract & Long-run & Ex-ante & Half-life & CV$^2$ & Long-run & Ex-ante & Half-life & CV$^2$ & Long-run & Ex-ante", rows[:-1], r"\scriptsize\setlength{\tabcolsep}{2pt}")
    E = X["A9_scheduled_announcements"]["long"]
    nm = {"fomc_statement": "FOMC statement (14:00)", "fomc_press_conference": "FOMC press conference (14:30)", "fomc_minutes": "FOMC minutes (14:00)", "petroleum_report": "Petroleum status report (CL, Wednesday 10:30)"}
    mu = E["calendar_scaling"]["variance_multipliers"]
    rows = [f"{nm[k]} & {v['n']} & {v['median_burst']:.2f} & {100*v['share_of_fourth_moment']:.1f} & {mu[k]:.1f} \\\\" for k, v in E["by_event"].items()]
    s += table("Experiment A9, long sample: windows with a scheduled announcement, median ratio of realized to ex-ante variance, share of the fourth moment of the ex-ante-scaled term (\\%), and variance multiplier estimated on the first half of the sample.",
               "tab:s_events", "lrrrr", "Event & Windows & Realized/ex-ante & Fourth moment & Multiplier", rows, r"\footnotesize\setlength{\tabcolsep}{4pt}")

    s += "\n\\section{Long sample (experiment A7)}\n"
    rows = []
    for iv in ["5m", "1m"]:
        L = json.load(open(f"results/long/backtest_summary_{iv}.json"))
        for sym, v in L["instruments"].items():
            rows.append(f"{sym} & {iv} & {v['n_days']} & {v['n_windows']} & {1e4*v['sigma_bar']:.1f} & {ci(v['kurtosis_unconditional'], 1)} & {ci(v['kurtosis_exante'], 1)} & {ci(v['kurtosis_expost'])} \\\\")
        rows.append("\\midrule")
    s += table("Long sample (Dukascopy quotes, 2019--2025) by contract and bar size.", "tab:s_long", "llrrrccc",
               "Contract & Bars & Days & Windows & $\\bar\\sigma$ & Long-run & Ex-ante & Realized", rows[:-1], r"\scriptsize")
    d = pd.read_csv("results/long/backtest_windows_1m.csv.gz")
    d["year"] = d.day.str[:4]
    rows = []
    for y, g in d.groupby("year"):
        rows.append(f"{y} & {len(g)} & {stats.kurtosis(g.S_uncond):.1f} & {stats.kurtosis(g.S_exante):.1f} & {stats.kurtosis(g.S_expost):.2f} \\\\")
    crisis = d.day.str[:7].isin(["2020-03", "2020-04", "2020-05"])
    for lab, g in [("All", d), ("Without Mar--May 2020", d[~crisis]), ("Without crude oil", d[d.sym != "CL"])]:
        rows.append(("\\midrule\n" if lab == "All" else "") + f"{lab} & {len(g)} & {stats.kurtosis(g.S_uncond):.1f} & {stats.kurtosis(g.S_exante):.1f} & {stats.kurtosis(g.S_expost):.2f} \\\\")
    s += table("Long sample, 1-minute bars: excess kurtosis by calendar year and robustness to the March--May 2020 crisis and to crude oil.",
               "tab:s_years", "lrrrr", "Period & Windows & Long-run & Ex-ante & Realized", rows)
    s += fig("long/fig_backtest_5m", "Long sample, 5-minute bars.", "fig:s_long5")

    s += "\n\\section{Calibrated impact (experiment A3)}\n"
    ic = pd.read_csv("results/impact_calibration.csv")
    names = {"TWAP": "TWAP", "VWAP": "VWAP", "AC_linear": "AC linear", "AC_adaptive": "AC adaptive", "Power_opt": "Concave opt."}
    rows = []
    for Y in sorted(ic.Y.unique()):
        for kT in sorted(ic.kT.unique()):
            for st in ["VWAP", "AC_linear", "AC_adaptive", "Power_opt"]:
                q = ic[(ic.Y == Y) & (ic.kT == kT) & (ic.strategy == st)].groupby("phi").objective_vs_twap_pct.mean()
                rows.append(f"{Y:g} & {kT:g} & {names[st]} & " + " & ".join(f"{q[p]:+.1f}" for p in sorted(q.index)) + " \\\\")
            rows.append("\\midrule")
    phis = sorted(ic.phi.unique())
    s += table("Out-of-sample mean--variance objective relative to TWAP (\\%), pooled over contracts, for every impact constant $Y$, risk level $\\kappa T$ and participation rate $\\phi$.",
               "tab:s_impact_all", "llr" + "r" * len(phis), "$Y$ & $\\kappa T$ & Schedule & " + " & ".join(f"$\\phi={100*p:g}\\%$" for p in phis), rows[:-1])
    q = ic[(ic.Y == ic.Y.max()) & (np.isclose(ic.phi, 0.05))]
    rows = []
    for sym, g in q.groupby("sym"):
        for kT, h in g.groupby("kT"):
            cells = " & ".join(f"{h[h.strategy == st].mean_bps.iloc[0]:.2f} / {h[h.strategy == st].sd_bps.iloc[0]:.1f}" for st in ["TWAP", "VWAP", "AC_linear", "AC_adaptive", "Power_opt"])
            rows.append(f"{sym} & {kT:g} & {h.c_hat_bps.iloc[0]:.1f} & {cells} \\\\")
    s += table(f"Calibrated impact by contract ($Y={ic.Y.max():g}$, $\\phi=5\\%$): ex-ante TWAP cost $\\hat c$ (bps) and, for each schedule, mean / standard deviation of the shortfall (bps) in the evaluation half.",
               "tab:s_impact_contract", "lrr" + "c" * 5, "Contract & $\\kappa T$ & $\\hat c$ & TWAP & VWAP & AC lin. & AC adapt. & Concave", rows, r"\scriptsize")

    s += "\n\\section{Replication}\n"
    L_ = labels("A")
    s += (f"Experiments: A1 (Section {L_['sec:distribution']}), A2 (Section {L_['sec:market']}), A3 (Section {L_['sec:impactcal']}), "
          f"A4--A6 (Section {L_['sec:tailsource']}), A7 (Section {L_['sec:long']}), A8 (Section {L_['sec:fitted']}), A9 (Section {L_['sec:tailsource']}). "
          "The tables of this supplement are written by the script that generates it from the committed results; A1, A4--A6, A8 and A9 rerun in minutes from the committed per-window statistics. "
          "A2 and A3 need raw intraday bars, which are not redistributed; a rerun downloads a newer sample. A7 runs on a build server from public Dukascopy quotes.\n")
    return s + END


# ============================================================== Paper B
def paper_b():
    s = PRE % "Execution Games with Permanent Price Impact: Explicit Equilibria, Mean-Field Limit and Benchmarks for Reinforcement Learning"
    s += "\n\\section{Experiments}\n"
    s += table("Experiments and the part of the main paper that uses them.", "tab:s_reg", "lp{12.5cm}", "Id & Content",
               ["B1 & Equilibria of the game: closed form, heterogeneous risk aversion, mean-field limit, comparison with the discretised game \\\\",
                "B2 & PPO in the single-agent problem under Heston volatility, against TWAP and static and adaptive Almgren--Chriss \\\\",
                "B3 & PPO as a best-responder when the opponents play the equilibrium or Almgren--Chriss \\\\",
                "B4 & Fictitious play with PPO best responses, starting from Almgren--Chriss \\\\",
                "B5, B5b & Experiment B3 for other $N$ and $\\gamma$; the two failures repeated with a logistic action \\\\",
                "B6 & Conditioning of the boundary-value problem, selling speed, cost of competition by calibration and under mean-field scaling \\\\",
                "B7 & Exact optimum of the single-agent learning problem \\\\",
                "B8 & Closed-form cost ratio, unequal sizes, discrete against continuous objective, faster variance \\\\"])
    s += "\n\\section{Learning set-up}\n"
    rows = ["Algorithm & PPO with generalised advantage estimation (Stable-Baselines3) \\\\",
            "Networks & separate actor and critic, two hidden layers of 64 units \\\\",
            "Learning rate / steps per update / minibatch / epochs & $3\\times10^{-4}$ / 2048 / 256 / 10 \\\\",
            "Discount / GAE parameter / clip range / entropy bonus & 1 / 0.95 / 0.2 / 0 \\\\",
            "Training steps & B2: $10^6$; B3, B5: $3\\times10^5$; B4: $3\\times10^5$ then $10^5$ per round \\\\",
            "Seeds & 0, 1, 2 \\\\",
            "Horizon & $n=50$ steps, last step liquidates \\\\",
            "Observation & B2: $(I_k/Q,\\,t_k,\\,\\sigma_{t_k}/\\sigma)$; B3--B5: $(I_k/Q,\\,t_k)$ \\\\",
            "Action & fraction of current inventory, clipped Gaussian on $[0,1]$; B5b: logistic map of an unbounded action \\\\",
            "Parameters & $\\eta=2.5\\times10^{-7}$, $\\lambda=0.05$, $\\sigma=0.02$, $Q=100$, $T=1$; Heston $(\\kappa_V,\\theta,\\xi,\\rho)=(3.5, 0.04, 0.3, -0.65)$ \\\\",
            "Evaluation & B2, B7: 2000 held-out paths per seed, common random numbers; B3--B5: deterministic policy \\\\"]
    s += table("Learning set-up common to the experiments.", "tab:s_setup", "p{5.2cm}p{9.3cm}", "Item & Setting", rows)

    s += "\n\\section{Single agent under Heston volatility (experiments B2, B7)}\n"
    rows = []
    h = json.load(open("results/heston_dp.json"))
    for seed in [0, 1, 2]:
        x = json.load(open(f"results/ppo_summary_seed{seed}.json"))["methods"]
        g = h["seeds"][str(seed)]
        for m in ["TWAP", "AC", "AC-adaptive", "PPO"]:
            v = x[m]
            rows.append(f"{seed} & {m} & {100*v['mean_objective']:.4f} & {v['mean_IS_bps']:.2f} & {v['std_IS_bps']:.1f} & {v['avg_inventory_pct']:.1f} & {g[m]['gap_to_optimal_pct']:+.4f} \\\\")
        rows.append(f"{seed} & Exact optimum & {100*g['DP_optimal']['mean_objective']:.4f} & -- & -- & -- & 0 \\\\")
        rows.append("\\midrule")
    s += table("Held-out results by seed (2000 paths each): objective ($\\times10^{-2}$), mean and standard deviation of the shortfall (bps), time-averaged inventory (\\%), and gap to the exact optimum of experiment B7 (\\%).",
               "tab:s_b2", "llrrrrr", "Seed & Policy & Objective & Mean IS & Std IS & Inventory & Gap to optimum", rows[:-1], r"\scriptsize")
    s += f"\nThe expected optimal objective from the recursion is ${100*h['optimal_expected_objective']:.4f}\\times10^{{-2}}$; the optimal policy averages ${100*h['dp_mc_objective_mean']:.4f}\\times10^{{-2}}$ on the held-out paths. "
    R8 = json.load(open("results/paperB_review_checks.json"))
    s += (f"The difference is sampling error: the standard error of the average over the 6000 held-out paths is about ${100*R8['B8d_adaptive_rule']['representative']['path_sd_of_optimum']/6000**0.5:.4f}\\times10^{{-2}}$. "
          "The gaps in the table compare policies on the same paths and are not affected by it.\n")

    s += "\n\\section{Best responses in the game (experiments B3, B5, B5b)}\n"
    g = json.load(open("results/ppo_game.json"))
    rows = []
    for sc, lab in [("nash", "Nash"), ("ac", "Almgren--Chriss")]:
        for seed, v in g[sc]["ppo"].items():
            rows.append(f"{lab} & {seed} & {100*v['objective']:.4f} & {100*g[sc]['benchmarks']['best_response']:.4f} & {v['gap_to_br_pct']:.3f} & {v['sup_dist_to_br']:.2f} \\\\")
    s += table("Experiment B3 by seed ($N=5$, $\\gamma=10^{-6}$): PPO objective, exact best-response objective ($\\times10^{-2}$), gap (\\%) and largest inventory distance (contracts).",
               "tab:s_b3", "lrrrrr", "Opponents & Seed & PPO & Best response & Gap & $\\sup|I-I^{\\rm BR}|$", rows)
    rows = []
    for f in sorted(glob.glob("results/ppo_game_N*_g*.json")):
        m = re.search(r"_N(\d+)_g([0-9.e-]+?)(_sigmoid_s(\d))?\.json", f)
        x = json.load(open(f))["nash"]
        act = "logistic" if m.group(3) else "clipped"
        for seed, v in x["ppo"].items():
            rows.append((int(m.group(1)), float(m.group(2)), act, int(seed),
                         f"{m.group(1)} & {eta_tex(m.group(2))} & {act} & {seed} & {v['gap_to_br_pct']:.3f} & {v['sup_dist_to_br']:.2f} & {x['summary']['ac_gap_pct']:.2f} \\\\"))
    rows = [r[-1] for r in sorted(rows)]
    s += table("Experiments B5 and B5b by seed: gap of PPO to the exact best response against Nash opponents (\\%), largest inventory distance (contracts) and the gap of the Almgren--Chriss schedule (\\%).",
               "tab:s_b5", "lllrrrr", "$N$ & $\\gamma$ & Action & Seed & PPO gap & $\\sup|I-I^{\\rm BR}|$ & AC gap", rows, r"\scriptsize")

    s += "\n\\section{Learning dynamics (experiment B4)}\n"
    rows = []
    picks = [0, 1, 2, 4, 8, 12]
    for f in sorted(glob.glob("results/ppo_multiagent_N*_seed*.json"), key=lambda f: (int(re.search(r"_N(\d+)", f).group(1)), f)):
        r = json.load(open(f))
        N, seed = r["config"]["N"], r["config"]["seed"]
        d, e = r["ppo_dynamics"], r["exact_br_dynamics"]
        cells = " & ".join(f"{d[k]['exploitability_pct']:.3g}" if k < len(d) else "--" for k in picks)
        rows.append(f"{N} & {seed} & {cells} & {d[-1]['sup_to_nash']:.2f} & {e[-1]['exploitability_pct']:.1g} \\\\")
    s += table("Experiment B4: exploitability (\\%) of the population schedule by round, final distance to the Nash schedule (contracts) and the exploitability of the exact best-response dynamics after the last round.",
               "tab:s_b4", "rr" + "r" * len(picks) + "rr", "$N$ & Seed & " + " & ".join(f"R{k}" for k in picks) + " & $\\sup|I-I^{\\rm Nash}|$ & Exact", rows, r"\scriptsize")
    s += fig("fig_ppo_multiagent_N2_seed0", "Experiment B4, $N=2$, seed 0.", "fig:s_b4_2")
    s += fig("fig_ppo_multiagent_N10_seed0", "Experiment B4, $N=10$, seed 0.", "fig:s_b4_10")

    s += "\n\\section{Checks and sensitivity of the game (experiments B1, B6)}\n"
    a = json.load(open("results/analytic_summary.json"))
    rows = [f"{N} & " + " & ".join(f"{v:.3f}" for v in c.values()) + " \\\\" for N, c in a["game_discrete_check"].items()]
    s += table(f"Largest difference (contracts) between the exact equilibrium of the discretised game and the closed form of Theorem {labels('B')['thm:nash']}, by number of steps $n$ ($\\gamma=10^{{-6}}$).",
               "tab:s_disc", "r" + "r" * len(next(iter(a["game_discrete_check"].values()))), "$N$ & " + " & ".join(f"$n={n}$" for n in next(iter(a["game_discrete_check"].values()))), rows)
    x = json.load(open("results/paperB_extras.json"))
    rows = []
    for kT, v in x["B6c_sensitivity"].items():
        rows.append(f"{float(kT):g} & {v['sigma']:.4f} & " + " & ".join(f"{100*(c['total_ratio']-1):.1f} / {100*(c['temp_risk_ratio']-1):.1f}" for c in v["by_N"].values()) + " \\\\")
    Ns = list(next(iter(x["B6c_sensitivity"].values()))["by_N"])
    s += table("Experiment B6: per-trader cost of competition relative to the cooperative solution (\\%), total / temporary impact and risk only, at fixed $\\gamma=10^{-6}$, with $\\sigma$ varied to set $\\kappa T$.",
               "tab:s_sens", "rr" + "c" * len(Ns), "$\\kappa T$ & $\\sigma$ & " + " & ".join(f"$N={n}$" for n in Ns), rows)
    M = x["B6d_meanfield_cost"]["by_N"]
    rows = [f"{k} & {100*(v['total_ratio']-1):.2f} & {100*(v['temp_risk_ratio']-1):.2f} \\\\" for k, v in M.items()]
    s += table(f"Experiment B6: cost of competition under mean-field scaling $\\gamma=\\tilde\\gamma/N$, $\\tilde\\gamma={x['B6d_meanfield_cost']['gamma_tilde']:g}$ (\\%).",
               "tab:s_mf", "lrr", "$N$ & Total & Temporary and risk", rows)
    s += (f"\nConditioning (experiment B6): over {x['B6a_phi12']['n_cases']} random draws of $N\\le20$, $\\lambda_i\\in[0,0.2]$ and $\\gamma$, "
          f"the smallest ratio of the smallest to the largest singular value of $\\Phi_{{12}}$ was {sci(x['B6a_phi12']['min_ratio'])}. "
          f"Competition accelerates selling: over {x['B6b_sell_faster']['n_cases']} configurations, the largest value of the equilibrium inventory "
          f"minus the stand-alone inventory with equal sizes and risk aversions was {sci(x['B6b_sell_faster']['max_violation'])} (rounding error), so the equilibrium inventory is never above the stand-alone one. "
          "The conditioning concerns the matrix-exponential solution of the boundary-value problem for unequal risk aversions. It has no bearing on the speed of the learning dynamics, which use the best response at each round.\n")
    b = R8["B8a_cost_ratio"]
    rows = [" & ".join(f"{100*(v-1):.1f}" for v in b["fixed_gamma"].values()) + " & 50.0 \\\\"]
    s += table("Experiment B8: excess cost of competition (\\%) from the closed form in the main paper, fixed $\\gamma=10^{-6}$. The last column is the limit.", "tab:s_ratio", "r" * (len(b["fixed_gamma"]) + 1),
               " & ".join(f"$N={k}$" for k in b["fixed_gamma"]) + " & $N\\to\\infty$", rows)
    rows = []
    for N, v in R8["B8b_unequal_sizes"].items():
        for q, x8 in v.items():
            rows.append(f"{N[1:]} & {q} & {abs(min(x8['min_inventory_pct_of_order'], 0)):.1f} & {'--' if x8['t_first_short'] is None else format(x8['t_first_short'], '.3f')} & {max(x8['max_above_alone_pct_of_order'], 0):.3f} & {x8['max_below_alone_pct_of_order']:.1f} \\\\")
        rows.append("\\midrule")
    s += table("Experiment B8: equal risk aversion, unequal sizes ($\\gamma=10^{-6}$). Largest short position, first time the inventory is negative, and largest distance above and below the stand-alone schedule, all in \\% of the trader's own order.",
               "tab:s_sizes", "rrrrrr", "$N$ & $Q_i/\\bar Q$ & Short & From $t/T$ & Above alone & Below alone", rows[:-1])
    lab8 = {"representative": "Representative", "fitted, two-month sample": "Fitted, two months", "fitted, seven-year sample": "Fitted, seven years"}
    rows = [f"{lab8[k]} & {v['half_life_days']:.1f} & {v['cv2']:.2f} & {v['adaptive_gap_pct']:.2g} & {v['static_gap_pct']:.1f} & {v['low_risk']['adaptive_gap_pct']:.1g} & {v['low_risk']['static_gap_pct']:.1f} \\\\" for k, v in R8["B8d_adaptive_rule"].items()]
    s += table("Experiment B8: gap to the exact optimum (\\%) of the adaptive and static Almgren--Chriss rules, by variance parameters, at $\\kappa T=8.94$ and $\\kappa T=1$. Half-life of variance in trading days; CV$^2$: squared coefficient of variation of variance.",
               "tab:s_fast", "lrrrrrr", "Parameters & Half-life & CV$^2$ & Adaptive, 8.94 & Static, 8.94 & Adaptive, 1 & Static, 1", rows)

    s += "\n\\section{Replication}\n"
    L_ = labels("B")
    s += (f"Experiments: B1 and B6 (Section {L_['sec:game']}), B2 and B7 (Section {L_['sec:drl_single']}), B3 (Section {L_['sec:drl_game']}), "
          f"B4, B5 and B5b (Section {L_['sec:drl_dynamics']}), B8 (Sections {L_['sec:game']} and {L_['sec:drl']}). "
          "B1, B6, B7 and B8 rerun in minutes; B3 and B5b in about an hour on a laptop; B2, B4 and B5 run on a build server. "
          "No market data are used.\n")
    return s + END


if __name__ == "__main__":
    open("papers/A/supplement.tex", "w").write(paper_a())
    open("papers/B/supplement.tex", "w").write(paper_b())
    print("wrote papers/A/supplement.tex and papers/B/supplement.tex")
