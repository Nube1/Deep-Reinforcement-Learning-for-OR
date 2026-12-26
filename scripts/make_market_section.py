"""Write the paper's market-data section from results/backtest_summary_<interval>.json.

Uses 5-minute bars as the main sample and 1-minute bars, if present, as a
robustness check.  Produces in the given directory:
  market_macros.tex   - macros used in the abstract and conclusion
  market_section.tex  - the section, with table and figure
Usage:  python scripts/make_market_section.py path/to/paper_dir [A]   (A: tail-risk paper, no learning section)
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
A8 = json.load(open("results/paperA_identification.json"))["A8_heston_estimated"]
fs, fl = A8["short"]["pooled"], A8["long"]["pooled_ex_CL"]


def rng_(e, q):
    v = sorted(e[c][q][0] for c in ("trading", "calendar"))
    return f"{v[0]:.1f} to {v[1]:.1f}"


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
               "The volatility that produces the tails is therefore volatility during the order that the estimate from the preceding six hours misses. "
               "This comparison does not by itself reject the Heston model. If variance reverts quickly, a six-hour estimate is out of date, and scaling by realized volatility removes the tails under any model in which returns are Gaussian given the variance path. "
               "Section~\\ref{sec:fitted} takes up this point with estimated parameters. "
               f"In the 1\\% most extreme windows the realized variance is a median {td['median_rv_over_exante_top1pct']:.1f} times its ex-ante estimate "
               f"(maximum {td['max_rv_over_exante']:.0f}); these windows account for {td['share_fourth_moment_top1pct']*100:.0f}\\% of the fourth moment, "
               f"and without them the ex-ante-scaled kurtosis falls to {td['kurtosis_exante_without_top1pct']:.1f}. "
               f"Of the 20 most extreme windows, {td['top20_windows_sharing_day_and_time_with_another_contract']} share their day and time with another contract, "
               "which points to market-wide shocks, such as jumps \\citep{BNS2004} or news \\citep{Andersen2003}; extreme versions of such episodes are documented by \\citet{Kirilenko2017}.")
    summary_sentence = (f"On {P['n_windows']} execution windows in six futures markets, execution risk has excess kurtosis near {ku[0]:.0f}, against about 1 under a Heston model with commonly used parameters. "
                        f"Fitted to the intraday data, the Heston model needs variance that reverts within about a day, and then implies {rng_(fs, 'long_run')}.")
else:
    verdict = "Neither normalisation removes the excess kurtosis, so neither mechanism explains the tails in this sample."
    summary_sentence = f"On {P['n_windows']} execution windows in six futures markets, execution risk is markedly fat-tailed."
sig = [(e, p, v[p]) for e, v in P["strategy_diff_bps"].items() for p in ["TWAP", "AC-adaptive"] if v[p]["p"] < 0.05]
strat_sig = ("" if not sig else " The only differences significant at the 5\\% level are " + "; ".join(
    f"{p} at $\\eta={eta_tex(e)}$ ({r['mean']:+.2f} bps, $p={r['p']:.3f}$)" for e, p, r in sig) + ".")
cvar_txt = (f"For the pooled long-run-scaled term, the ratio of $\\CVaR_\\alpha$ to that of a Gaussian with the same variance "
            f"is {cv['0.95']:.2f} at $\\alpha=0.95$, {cv['0.99']:.2f} at $0.99$ and {cv['0.995']:.2f} at $0.995$, larger than the values of Section~\\ref{{sec:cvar}} under the representative Heston parameters.")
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

\\paragraph{{Data}} We use {main_iv.replace('m', '-minute')} bars for {['zero','one','two','three','four','five','six','seven','eight'][len(syms)] if len(syms)<9 else len(syms)} liquid futures contracts from Yahoo Finance: {inst_list}. The bars are collected by a scheduled pipeline in the code repository, and the sample runs from {first} to {last} ({min(days) if min(days)==max(days) else f'{min(days)}--{max(days)}'} trading days per contract). Within regular trading hours we form non-overlapping 30-minute execution windows starting at 10:00, 10:30, \\dots, 15:30 New York time, which gives {P['n_windows']} windows in total. Prices are normalised by the arrival price. Ex-ante volatility is the realized variance over the {d['trail_min']//60} hours before the window, including the overnight session, rescaled to 30 minutes. Neither the windows nor the six hours before them span the daily session break at 17:00, so a change of contract at the break does not enter the returns we use.

\\paragraph{{Volatility level}} Average 30-minute volatility ranges from {min(v['sigma_bar'] for v in d['instruments'].values())*1e4:.0f} to {max(v['sigma_bar'] for v in d['instruments'].values())*1e4:.0f} basis points across contracts (Table~\\ref{{tab:market}}). This is an order of magnitude below the illustrative $\\sigma=0.02$ of Sections~\\ref{{sec:control}}--\\ref{{sec:drl}}. With $\\lambda={d['lam']}$ and $\\eta={eta_tex(eta_mid)}$, the implied $\\kappa T$ is between {min(v['by_eta'][eta_mid]['kappaT_AC'] for v in d['instruments'].values()):.1f} and {max(v['by_eta'][eta_mid]['kappaT_AC'] for v in d['instruments'].values()):.1f}, so at realistic volatility the Almgren--Chriss schedule is much closer to TWAP than under the illustrative parameters.

\\paragraph{{What drives the tails}} This analysis needs no impact assumption. For the Almgren--Chriss schedule we compute the price-risk part of the shortfall, $S=-\\sum_kI_k(P_{{k+1}}-P_k)$, in every window. To pool contracts we divide $S$ by the contract's long-run volatility; this leaves the window-to-window variation in volatility in place. We then divide instead by the ex-ante volatility, which removes it to the extent that it is predictable. Pooled over all windows, the excess kurtosis is {ci(ku)} after the first normalisation and {ci(ke)} after the second (point estimate and 95\\% bootstrap interval; \\citealp{{EfronTibshirani1993}}). Under the Heston model of Section~\\ref{{sec:heston}} with its representative parameters the first number would be about 1. Estimating volatility from a finite window itself fattens the tails of the scaled variable; for Gaussian returns this effect is about {floor:.2f} here, and this is the relevant benchmark for the values below. {verdict}{rob_txt} {cvar_txt} Results by contract are in Table~\\ref{{tab:market}} and Figure~\\ref{{fig:market}}.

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

\\paragraph{{Strategies under linear impact}} With the linear impact of the simulations, volatility estimated on the first half of each contract's sample and the strategies compared on the second half (Table~\\ref{{tab:market_strat}}), the differences between TWAP, static and adaptive Almgren--Chriss are fractions of a basis point, against shortfall standard deviations of several basis points.{strat_sig} Section~\\ref{{sec:impactcal}} replaces the assumed coefficient by a calibrated one.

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
# ---------------------------------------------------------------- calibrated impact
imp_txt = ""
if os.path.exists("results/impact_calibration.json"):
    ic = json.load(open("results/impact_calibration.json"))
    isyms = [k for k in ic if not k.startswith("_")]
    Ys = sorted({r["Y"] for r in ic["_pooled"]}); phis = sorted({r["phi"] for r in ic["_pooled"]}); kTs = sorted({r["kT"] for r in ic["_pooled"]})
    Ym, pm = Ys[-1], phis[len(phis) // 2]

    def cfg(sym, phi, kT, Y=Ym):
        return ic[sym]["configs"][f"Y={Y},phi={phi},kT={kT}"]
    lin = ic["_paper_linear_twap_cost_bps"]
    c_mid = [cfg(s_, pm, kTs[0])["c_hat_bps"] for s_ in isyms]
    real_mid = [cfg(s_, pm, kTs[0])["strategies"]["TWAP"]["impact_bps"] for s_ in isyms]
    excess = 100 * (sum(r / c for r, c in zip(real_mid, c_mid)) / len(isyms) - 1)
    rows_i = []
    for s_ in isyms:
        v = ic[s_]
        cs = " & ".join(f"{cfg(s_, ph, kTs[0])['c_hat_bps']:.1f}" for ph in phis)
        rows_i.append(f"{s_} & {v['sigma_D_bps']:.0f} & {v['V_D']/1e3:,.0f} & {100*v['window_share_of_day']:.1f} & {cs} & "
                      f"{cfg(s_, pm, kTs[0])['strategies']['TWAP']['impact_bps']:.1f} \\\\")
    pool = {(r["Y"], r["phi"], r["kT"], r["strategy"]): r for r in ic["_pooled"]}
    snames = {"VWAP": "VWAP (ex-ante profile)", "AC_linear": "AC, linearised $\\eta_{\\rm eq}$", "AC_adaptive": "AC-adaptive, $\\eta_{\\rm eq}$", "Power_opt": "Optimum under $|v|^{3/2}$"}
    rows_s = []
    for st in (["VWAP"] if (Ym, pm, kTs[0], "VWAP") in pool else []) + ["AC_linear", "AC_adaptive", "Power_opt"]:
        rows_s.append(snames[st] + " & " + " & ".join(f"{pool[(Ym, ph, kT, st)]['objective_vs_twap_pct']:+.1f}" for kT in kTs for ph in phis) + " \\\\")
    def obj(st, kT, ph=pm, Y=Ym):
        return pool[(Y, ph, kT, st)]["objective_vs_twap_pct"]
    best = {kT: min(["AC_linear", "AC_adaptive", "Power_opt"], key=lambda st: obj(st, kT)) for kT in kTs}
    gap = [obj("AC_linear", kT) - obj("Power_opt", kT) for kT in kTs]
    lowY = [cfg(s_, pm, kTs[0], Ys[0])["c_hat_bps"] for s_ in isyms]
    trio = ["AC_linear", "AC_adaptive", "Power_opt"]
    allcfg = [(Y, ph, kT) for Y in Ys for ph in phis for kT in kTs]
    pow_best = all(min(trio, key=lambda st: pool[(c[0], c[1], c[2], st)]["objective_vs_twap_pct"]) == "Power_opt" for c in allcfg)
    lin_worst = all(max(trio, key=lambda st: pool[(c[0], c[1], c[2], st)]["objective_vs_twap_pct"]) == "AC_linear" for c in allcfg)
    pow_faster = all(pool[(c[0], c[1], c[2], "Power_opt")]["impact_bps"] > pool[(c[0], c[1], c[2], "AC_linear")]["impact_bps"] for c in allcfg)
    if pow_best:
        rank_txt = "The schedule that is optimal for the concave cost has the best objective in every configuration."
    else:
        rank_txt = "The best schedule is " + ", ".join(f"{best[k].replace('_', ' ')} at $\\kappa T={k:g}$" for k in kTs) + "."
    why_txt = (" The concave-cost optimum trades faster than the linearised rule (its realized impact is higher): under concave impact, fast trading costs less than the linear model believes, so the linear rule front-loads too little."
               if pow_faster else "")
    robust_txt = ("This ranking holds at every value of $Y$, $\\phi$ and $\\kappa T$ considered." if (pow_best and lin_worst)
                  else "The ranking varies across $Y$, $\\phi$ and $\\kappa T$; full results are in the replication files.")
    vwap_txt = ""
    if (Ym, pm, kTs[0], "VWAP") in pool:
        vw_imp = [pool[(Y, ph, kTs[0], "TWAP")]["impact_bps"] - pool[(Y, ph, kTs[0], "VWAP")]["impact_bps"] for Y in Ys for ph in phis]
        vw_low = all(pool[(c[0], c[1], c[2], "VWAP")]["impact_bps"] <= min(pool[(c[0], c[1], c[2], st)]["impact_bps"] for st in trio + ["TWAP"]) for c in allcfg)
        vwap_txt = (" VWAP, which follows the slot's ex-ante volume profile, has "
                    + ("the lowest impact cost of all schedules in every configuration" if vw_low else "lower impact than TWAP")
                    + f", {min(vw_imp):.2f} to {max(vw_imp):.2f} basis points below TWAP: it avoids trading into thin bars, which the square-root cost penalises. "
                    "It does not reduce price risk, so its gain in the mean--variance objective is smaller than that of the risk-averse schedules.")
    imp_txt = f"""
\\subsection{{Impact calibrated to the square-root law}}\\label{{sec:impactcal}}
Bars contain no fills, so impact cannot be measured from them. It can, however, be calibrated. Studies of large proprietary and broker metaorder data find that the average cost per unit of a metaorder of size $Q$ is close to $Y\\sigma_D\\sqrt{{Q/V_D}}$, where $\\sigma_D$ is daily volatility, $V_D$ daily volume and $Y$ a constant of order one \\citep{{Almgren2005,Toth2011,Bucci2019,Bouchaud2018}}. Every input except $Y$ is observable in our bars, so we set $Y\\in\\{{{', '.join(f'{y:g}' for y in Ys)}\\}}$ and measure the rest. For each contract, $\\sigma_D$ is the realized volatility of all 5-minute bars of the day and $V_D$ the day's traded volume. The order is a fixed fraction $\\phi\\in\\{{{', '.join(f'{100*p:g}' for p in phis)}\\}}\\%$ of the volume expected in its 30-minute window. A child order $x_k$ in a step of length $\\Delta$ costs $x_k\\,c\\,\\sqrt{{(x_k/\\Delta)\\,\\bar v/v_k}}$, with $c=Y\\sigma_D\\sqrt{{Q/V_D}}$, where $v_k$ is the volume of that bar and $\\bar v$ the window average. A TWAP order in flat volume therefore pays exactly the square-root law, and trading into a thin bar costs more. Schedules use only first-half information: $\\hat c$ from the average $\\sigma_D$ and $V_D$, and the median volume of the window's time slot. Realized costs in the second half use that day's $\\sigma_D$, $V_D$ and bar volumes.

At $\\phi={100*pm:g}\\%$ and $Y={Ym:g}$ the calibrated TWAP cost is between {min(c_mid):.1f} and {max(c_mid):.1f} basis points (Table~\\ref{{tab:impactcal}}; Figure~\\ref{{fig:impactcal}}, left panel), and between {min(lowY):.1f} and {max(lowY):.1f} at $Y={Ys[0]:g}$. The linear coefficient $\\eta=2.5\\times10^{{-7}}$ used in Section~\\ref{{sec:drl}} and in Table~\\ref{{tab:market_strat}} implies {lin:.2f} basis points for the same TWAP order, so it understates realistic costs by a factor of {min(c_mid)/lin:.0f} to {max(c_mid)/lin:.0f}. Realized TWAP impact exceeds the ex-ante estimate by {excess:.0f}\\% on average: costs are convex in the participation rate, so variation in bar volume within the window and in daily volatility and volume raises the average cost.

We compare five schedules: TWAP; VWAP on the slot's volume profile estimated from the first half; Almgren--Chriss with the linear-equivalent coefficient $\\eta_{{\\rm eq}}=\\hat c$, which prices a TWAP order exactly like the square-root law; the same rule re-solved each step with ex-ante volatility; and the static optimum under $|v|^{{3/2}}$ cost from Section~\\ref{{sec:nonlinear}}. Risk aversion is set per contract so that $\\kappa T\\in\\{{{', '.join(f'{k:g}' for k in kTs)}\\}}$ at $\\eta_{{\\rm eq}}$. Table~\\ref{{tab:impactcal_strat}} reports the change in the mean--variance objective relative to TWAP, pooled with equal weight over contracts. Figure~\\ref{{fig:impactcal}} (right panel) plots the same comparison. {rank_txt}{vwap_txt} The linearised Almgren--Chriss schedule gives up {min(gap):.1f} to {max(gap):.1f} percentage points of the objective relative to it at $\\phi={100*pm:g}\\%$.{why_txt} {robust_txt} The improvements over TWAP come mainly from lower variance. A direct measurement of these costs requires fills, from proprietary execution records or order-by-order data.

\\begin{{table}}[t]
\\centering
\\caption{{Square-root impact calibration from 5-minute bars, $Y={Ym:g}$. $\\sigma_D$: daily realized volatility (bps); $V_D$: average daily volume (thousand contracts); window: median share of daily volume in a 30-minute window. $\\hat c$: ex-ante TWAP impact cost (bps) at participation $\\phi$. Last column: realized TWAP impact at $\\phi={100*pm:g}\\%$ in the evaluation half.}}
\\label{{tab:impactcal}}
\\small
\\begin{{tabular}}{{lrrr{'r' * len(phis)}r}}
\\toprule
 & $\\sigma_D$ & $V_D$ & Window (\\%) & {' & '.join(f'$\\hat c$, $\\phi={100*p:g}\\%$' for p in phis)} & Realized \\\\
\\midrule
{chr(10).join(rows_i)}
\\midrule
Paper's linear $\\eta$ & & & & \\multicolumn{{{len(phis)}}}{{c}}{{{lin:.2f} (any $\\phi$)}} & \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[t]
\\centering
\\caption{{Out-of-sample mean--variance objective relative to TWAP (\\%, negative is better) under calibrated square-root impact, $Y={Ym:g}$, pooled over {len(isyms)} contracts.}}
\\label{{tab:impactcal_strat}}
\\small
\\begin{{tabular}}{{l{'r' * (len(phis) * len(kTs))}}}
\\toprule
 & {' & '.join(f'\\multicolumn{{{len(phis)}}}{{c}}{{$\\kappa T={k:g}$}}' for k in kTs)} \\\\
 & {' & '.join(f'$\\phi={100*p:g}\\%$' for _ in kTs for p in phis)} \\\\
\\midrule
{chr(10).join(rows_s)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\textwidth]{{fig_impact_calibration}}
\\caption{{Left: calibrated TWAP impact cost by contract and participation rate, against the cost implied by the linear coefficient of Section~\\ref{{sec:drl}}. Right: out-of-sample objective relative to TWAP, pooled over contracts.}}
\\label{{fig:impactcal}}
\\end{{figure}}
"""
    macros += ("\\newcommand{\\marketimpact}{Calibrating impact to the square-root law with each contract's own volume and volatility gives TWAP costs of "
               f"{min(c_mid):.0f}--{max(c_mid):.0f} basis points at {100*pm:g}\\% participation, an order of magnitude above the linear impact coefficients common in simulation studies"
               + (", and under this impact the schedule that is optimal for concave costs beats the linearised Almgren--Chriss rule out of sample." if pow_best and lin_worst else ".")
               + "}\n")
else:
    macros += "\\newcommand{\\marketimpact}{}\n"
section += imp_txt

# ---------------------------------------------------------------- long history (Dukascopy), when available
long_txt = ""
lp = "results/long/backtest_summary_5m.json"
if os.path.exists(lp):
    L = json.load(open(lp))
    LP = L["pooled"]
    lsy = list(L["instruments"])
    lfirst = min(v["first_day"] for v in L["instruments"].values())
    llast = max(v["last_day"] for v in L["instruments"].values())
    lku, lke, lkp = LP["kurtosis_unconditional"], LP["kurtosis_exante"], LP["kurtosis_expost"]
    lcv = LP["cvar_ratio_vs_gaussian"]
    lrows = [f"{s_} & {v['n_days']} & {v['n_windows']} & {ci(v['kurtosis_unconditional'])} & {ci(v['kurtosis_exante'])} & {ci(v['kurtosis_expost'])} \\\\"
             for s_, v in L["instruments"].items()]
    ltd = LP["tail_diagnostics"]
    rob_txt_l, yr_txt = "", ""
    wf = "results/long/backtest_windows_1m.csv.gz"
    if os.path.exists(wf):
        import pandas as pd
        from scipy import stats as _st
        dw = pd.read_csv(wf)
        crisis = dw.day.str[:7].isin(["2020-03", "2020-04", "2020-05"])
        k_ex = (_st.kurtosis(dw[~crisis].S_uncond), _st.kurtosis(dw[~crisis].S_exante))
        k_nocl = (_st.kurtosis(dw[dw.sym != "CL"].S_uncond), _st.kurtosis(dw[dw.sym != "CL"].S_exante))
        yrs = dw.groupby(dw.day.str[:4]).apply(lambda g: _st.kurtosis(g.S_exante))
        rob_txt_l = (f" The largest values come from March--May 2020, when crude oil prices collapsed and US crude futures briefly traded below zero; "
                     f"on 1-minute bars, excluding those three months lowers the pooled long-run-scaled excess kurtosis from {_st.kurtosis(dw.S_uncond):.1f} to {k_ex[0]:.1f} "
                     f"but leaves the ex-ante-scaled value at {k_ex[1]:.1f}, and excluding crude oil altogether gives {k_nocl[0]:.1f} and {k_nocl[1]:.1f}.")
        yr_txt = (f" The ex-ante-scaled excess kurtosis is between {yrs.min():.1f} and {yrs.max():.1f} in every calendar year from {yrs.index.min()} to {yrs.index.max()}.")
    halves = lke[0] < 0.75 * lku[0]
    interp = ((f"Over seven years, scaling by ex-ante volatility lowers the excess kurtosis from {lku[0]:.1f} to {lke[0]:.1f}, "
               "so differences in the volatility level that are visible before the order account for about half of it. ") if halves else "") + (
              f"What remains is again removed by scaling with realized volatility ({ci(lkp)}), so it comes from volatility during the window that the ex-ante estimate misses. "
              f"The 1\\% most extreme windows account for {100*ltd['share_fourth_moment_top1pct']:.0f}\\% of the fourth moment, their realized variance is a median {ltd['median_rv_over_exante_top1pct']:.1f} times its ex-ante estimate, "
              f"and without them the ex-ante-scaled excess kurtosis falls to {ltd['kurtosis_exante_without_top1pct']:.1f}; "
              f"{ltd['top20_windows_sharing_day_and_time_with_another_contract']} of the 20 most extreme windows coincide with an extreme window in another market.")
    macros += (f"\\newcommand{{\\marketlong}}{{On {LP['n_windows']:,} windows from {lfirst[:4]} to {llast[:4]} the tails are fatter still: "
               f"excess kurtosis is {lku[0]:.0f}, and {lke[0]:.0f} after scaling by the volatility of the preceding hours. Without crude oil the two values are {fl['data']['long_run']:.0f} and {fl['data']['ex_ante']:.0f}, and the fitted Heston model gives tails of similar size or fatter. Scheduled announcements explain a small part of them.}}\n")
    long_txt = f"""
\\subsection{{A longer sample}}\\label{{sec:long}}
To check that the results are not specific to a few weeks, we repeat the analysis on 5-minute bars built from Dukascopy 1-minute quotes for {len(lsy)} index and commodity CFDs tracking the same markets ({', '.join(lsy)}), from {lfirst} to {llast}: {LP['n_windows']:,} windows in total. These series are dealer quotes with no usable volume, so we use them only for the impact-free tail analysis. The tails are much fatter than in the short sample. Pooled excess kurtosis is {ci(lku)} after scaling by long-run volatility, {ci(lke)} after scaling by ex-ante volatility and {ci(lkp)} after scaling by realized volatility, and the ratio of the 99\\% CVaR to that of a variance-matched Gaussian is {lcv['0.99']:.2f} (Table~\\ref{{tab:long}}). {interp}{rob_txt_l}{yr_txt} The short-sample pattern therefore holds over seven years: scaling by the volatility of the preceding hours leaves fat tails, and a Gaussian risk model understates them.

\\begin{{table}}[t]
\\centering
\\caption{{Long sample (Dukascopy, {lfirst[:4]}--{llast[:4]}), 5-minute bars, 30-minute windows: excess kurtosis of the Almgren--Chriss price-risk term with 95\\% bootstrap intervals.}}
\\label{{tab:long}}
\\small
\\begin{{tabular}}{{lrrccc}}
\\toprule
 & Days & Windows & Long-run & Ex-ante & Realized \\\\
\\midrule
{chr(10).join(lrows)}
\\midrule
Pooled & & {LP['n_windows']:,} & {ci(lku)} & {ci(lke)} & {ci(lkp)} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
else:
    macros += "\\newcommand{\\marketlong}{}\n"
section += long_txt

# Paper A (tail-risk paper) has no learning section: point the simulation references at Section 2.
if len(sys.argv) > 2 and sys.argv[2] == "A":
    for a_, b_ in [("Sections~\\ref{sec:control}--\\ref{sec:drl}", "Section~\\ref{sec:control}"),
                   ("used in Section~\\ref{sec:drl} and in Table", "used for illustration in Section~\\ref{sec:control} and in Table"),
                   ("linear coefficient of Section~\\ref{sec:drl}", "linear coefficient of Section~\\ref{sec:control}")]:
        section = section.replace(a_, b_)
    assert "sec:drl" not in section, "unhandled reference to sec:drl"
open(f"{out}/market_macros.tex", "w").write(macros)
open(f"{out}/market_section.tex", "w").write(section)
print(macros)
