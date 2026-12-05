"""Write the paper's market-data section from results/backtest_summary_<interval>.json.

Uses 5-minute bars as the main sample and 1-minute bars, if present, as a
robustness check.  Produces in the given directory:
  market_macros.tex   - macros used in the abstract and conclusion
  market_section.tex  - the section, with table and figure
Usage:  python scripts/make_market_section.py path/to/paper_dir
"""
import json
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "."
main_iv = "5m" if os.path.exists("results/backtest_summary_5m.json") else "1m"
d = json.load(open(f"results/backtest_summary_{main_iv}.json"))
rob = None
other = "1m" if main_iv == "5m" else None
if other and os.path.exists(f"results/backtest_summary_{other}.json"):
    rob = json.load(open(f"results/backtest_summary_{other}.json"))

P = d["pooled"]
syms = list(d["instruments"])
days = [v["n_days"] for v in d["instruments"].values()]
first = min(v["first_day"] for v in d["instruments"].values())
last = max(v["last_day"] for v in d["instruments"].values())
eta_mid = str(d["eta"][len(d["eta"]) // 2])
ku, ke = P["kurtosis_unconditional"], P["kurtosis_exante"]
floor = d["exante_noise_floor"]
separated = ke[2] < ku[1]           # intervals do not overlap
supports = ku[1] > 0 and separated
names = {"ES": "E-mini S\\&P~500", "NQ": "E-mini Nasdaq-100", "YM": "E-mini Dow", "RTY": "E-mini Russell~2000",
         "CL": "WTI crude oil", "GC": "gold"}


def ci(x):
    return f"{x[0]:.2f} $[{x[1]:.2f},{x[2]:.2f}]$"


def eta_tex(e):
    m, ex = f"{float(e):.1e}".split("e")
    return f"{m}\\times10^{{{int(ex)}}}"


inst_rows = []
for s in syms:
    v = d["instruments"][s]
    e = v["by_eta"][eta_mid]
    inst_rows.append(
        f"{s} & {v['n_days']} & {v['n_windows']} & {v['sigma_bar']*1e4:.1f} & {ci(v['kurtosis_unconditional'])} & "
        f"{ci(v['kurtosis_exante'])} & {e['kappaT_AC']:.2f} \\\\")
strat_rows = []
for e, v in P["strategy_diff_bps"].items():
    strat_rows.append(f"${eta_tex(e)}$ & {v['TWAP']['mean']:+.3f} ($p={v['TWAP']['p']:.2f}$) & "
                      f"{v['AC-adaptive']['mean']:+.3f} ($p={v['AC-adaptive']['p']:.2f}$) & {v['TWAP']['n']} \\\\")

kp = P["kurtosis_expost"]
td = P["tail_diagnostics"]
cv = P["cvar_ratio_vs_gaussian"]
exante_removes = ke[2] < ku[1]
expost_removes = kp[2] < ku[1]
if exante_removes:
    verdict = ("Scaling by ex-ante volatility removes most of the excess kurtosis, as Proposition~\\ref{prop:kurtosis} predicts: "
               "the tails reflect differences in the volatility level that are known before the order starts.")
    summary_sentence = (f"On {P['n_windows']} execution windows in six futures markets, the fat tails of execution risk largely disappear after scaling by ex-ante volatility, as the Heston analysis predicts.")
elif expost_removes:
    verdict = ("Scaling by ex-ante volatility does not reduce the excess kurtosis, whereas scaling by the volatility realized within the same window removes it "
               f"(excess kurtosis {ci(kp)}; the slightly negative value is the known effect of self-normalisation), in line with the near-Gaussianity of returns standardised by realized volatility \\citep{{Andersen2001}}. "
               "The tails therefore come from bursts of volatility inside the execution window that are not predictable from the preceding hours, "
               "not from the persistent differences in volatility level that drive Proposition~\\ref{prop:kurtosis}. "
               f"In the 1\\% most extreme windows the realized variance is a median {td['median_rv_over_exante_top1pct']:.1f} times its ex-ante estimate "
               f"(maximum {td['max_rv_over_exante']:.0f}); these windows account for {td['share_fourth_moment_top1pct']*100:.0f}\\% of the fourth moment, "
               f"and without them the ex-ante-scaled kurtosis falls to {td['kurtosis_exante_without_top1pct']:.1f}. "
               f"Of the 20 most extreme windows, {td['top20_windows_sharing_day_and_time_with_another_contract']} share their day and time with another contract, "
               "which points to market-wide shocks, such as jumps \\citep{BNS2004} or news \\citep{Andersen2003}, rather than contract-specific noise; extreme versions of such episodes are documented by \\citet{Kirilenko2017}.")
    summary_sentence = (f"On {P['n_windows']} execution windows in six futures markets, execution risk has excess kurtosis near {ku[0]:.0f}, several times the Heston prediction; "
                        "the tails come from volatility bursts inside the execution window that cannot be predicted beforehand, and the volatility-level variation of the Heston model explains little of them.")
else:
    verdict = "Neither normalisation removes the excess kurtosis, so neither mechanism explains the tails in this sample."
    summary_sentence = f"On {P['n_windows']} execution windows in six futures markets, execution risk is markedly fat-tailed."
sig = [(e, p, v[p]) for e, v in P["strategy_diff_bps"].items() for p in ["TWAP", "AC-adaptive"] if v[p]["p"] < 0.05]
strat_sig = ("" if not sig else " The only differences significant at the 5\\% level are " + "; ".join(
    f"{p} at $\\eta={eta_tex(e)}$ ({r['mean']:+.2f} bps, $p={r['p']:.3f}$)" for e, p, r in sig) + ".")
cvar_txt = (f"The tails matter for risk measurement: for the pooled long-run-scaled term, the ratio of $\\CVaR_\\alpha$ to that of a Gaussian with the same variance "
            f"is {cv['0.95']:.2f} at $\\alpha=0.95$, {cv['0.99']:.2f} at $0.99$ and {cv['0.995']:.2f} at $0.995$, larger than the Heston values of Section~\\ref{{sec:cvar}}.")
rob_txt = ""
if rob:
    rp = rob["pooled"]
    rob_txt = (f" With 1-minute bars ({rp['n_windows']} windows over the last month or so), the corresponding values are "
               f"{ci(rp['kurtosis_unconditional'])} and {ci(rp['kurtosis_exante'])}.")

macros = f"""\\newcommand{{\\marketwindows}}{{{P['n_windows']}}}
\\newcommand{{\\marketinstruments}}{{{len(syms)}}}
\\newcommand{{\\marketkurtraw}}{{{ku[0]:.2f}}}
\\newcommand{{\\marketkurtscaled}}{{{ke[0]:.2f}}}
\\newcommand{{\\marketsummary}}{{{summary_sentence}}}
"""

inst_list = ", ".join(f"{names.get(s, s)} ({s})" for s in syms)
section = f"""\\section{{Evidence from intraday futures data}}\\label{{sec:market}}

\\paragraph{{Data}} We use {main_iv.replace('m', '-minute')} bars for {['zero','one','two','three','four','five','six','seven','eight'][len(syms)] if len(syms)<9 else len(syms)} liquid futures contracts from Yahoo Finance: {inst_list}. The bars are collected by a scheduled pipeline in the code repository, and the sample runs from {first} to {last} ({min(days) if min(days)==max(days) else f'{min(days)}--{max(days)}'} trading days per contract). Within regular trading hours we form non-overlapping 30-minute execution windows starting at 10:00, 10:30, \\dots, 15:30 New York time, which gives {P['n_windows']} windows in total. Prices are normalised by the arrival price. Ex-ante volatility is the realized variance over the {d['trail_min']//60} hours before the window, including the overnight session, rescaled to 30 minutes.

\\paragraph{{Volatility level}} Average 30-minute volatility ranges from {min(v['sigma_bar'] for v in d['instruments'].values())*1e4:.0f} to {max(v['sigma_bar'] for v in d['instruments'].values())*1e4:.0f} basis points across contracts (Table~\\ref{{tab:market}}). This is an order of magnitude below the illustrative $\\sigma=0.02$ of Sections~\\ref{{sec:control}}--\\ref{{sec:drl}}. With $\\lambda={d['lam']}$ and $\\eta={eta_tex(eta_mid)}$, the implied $\\kappa T$ is between {min(v['by_eta'][eta_mid]['kappaT_AC'] for v in d['instruments'].values()):.1f} and {max(v['by_eta'][eta_mid]['kappaT_AC'] for v in d['instruments'].values()):.1f}, so at realistic volatility the Almgren--Chriss schedule is much closer to TWAP than in Figure~\\ref{{fig:ac}}.

\\paragraph{{What drives the tails}} This analysis needs no impact assumption. For the Almgren--Chriss schedule we compute the price-risk part of the shortfall, $S=-\\sum_kI_k(P_{{k+1}}-P_k)$, in every window. To pool contracts we divide $S$ by the contract's long-run volatility; this leaves the window-to-window variation in volatility in place. We then divide instead by the ex-ante volatility, which removes it to the extent that it is predictable. Pooled over all windows, the excess kurtosis is {ci(ku)} after the first normalisation and {ci(ke)} after the second (point estimate and 95\\% bootstrap interval; \\citealp{{EfronTibshirani1993}}). Under the calibrated Heston model of Section~\\ref{{sec:heston}} the first number would be about 1. Estimating volatility from a finite window itself fattens the tails of the scaled variable; for Gaussian returns this effect is about {floor:.2f} here, so values of that size are the relevant benchmark rather than zero. {verdict}{rob_txt} {cvar_txt} Results by contract are in Table~\\ref{{tab:market}} and Figure~\\ref{{fig:market}}.

\\begin{{table}}[t]
\\centering
\\caption{{Intraday futures, {main_iv.replace('m', '-minute')} bars, 30-minute windows. $\\bar\\sigma$: average 30-minute volatility (bps) on the first half of the sample. Excess kurtosis of the Almgren--Chriss price-risk term, scaled by long-run and by ex-ante volatility, with 95\\% bootstrap intervals. $\\kappa T$ at $\\eta={eta_tex(eta_mid)}$, $\\lambda={d['lam']}$.}}
\\label{{tab:market}}
\\small
\\begin{{tabular}}{{lrrrccr}}
\\toprule
 & Days & Windows & $\\bar\\sigma$ & Kurt.\\ (long-run) & Kurt.\\ (ex-ante) & $\\kappa T$ \\\\
\\midrule
{chr(10).join(inst_rows)}
\\midrule
Pooled & & {P['n_windows']} & & {ci(ku)} & {ci(ke)} & \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\paragraph{{Strategies}} Bars contain no fills, so temporary impact cannot be measured from them; we assume linear impact, although measured impact is closer to a square-root law \\citep{{Almgren2005,Toth2011}}. Volatility is estimated on the first half of each contract's sample, and the strategies are compared on the second half (Table~\\ref{{tab:market_strat}}). Under these assumptions the differences between TWAP, static and adaptive Almgren--Chriss are fractions of a basis point, against shortfall standard deviations of several basis points.{strat_sig} Ranking execution strategies on market data requires order-book data with fills, which we leave to future work.

\\begin{{table}}[t]
\\centering
\\caption{{Out-of-sample shortfall differences relative to static Almgren--Chriss (bps; paired $t$-test, pooled over contracts) under assumed linear impact $\\eta$.}}
\\label{{tab:market_strat}}
\\small
\\begin{{tabular}}{{lccr}}
\\toprule
$\\eta$ & TWAP $-$ AC & AC-adaptive $-$ AC & Windows \\\\
\\midrule
{chr(10).join(strat_rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\textwidth]{{fig_backtest_{main_iv}}}
\\caption{{Intraday futures, {first} to {last}. Left: normal Q--Q plot of the pooled Almgren--Chriss price-risk term, scaled by long-run and by ex-ante volatility. Right: excess kurtosis by contract with 95\\% bootstrap intervals.}}
\\label{{fig:market}}
\\end{{figure}}
"""
open(f"{out}/market_macros.tex", "w").write(macros)
open(f"{out}/market_section.tex", "w").write(section)
print(macros)
