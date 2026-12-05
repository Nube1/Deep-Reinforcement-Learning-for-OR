"""Write the paper's market-data section from results/backtest_summary.json.

Produces two LaTeX files in the given directory:
  market_macros.tex   - \\newcommand macros used in the abstract and conclusion
  market_section.tex  - the section itself
Usage:  python scripts/make_market_section.py path/to/paper_dir
"""
import json
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "."
d = json.load(open("results/backtest_summary.json"))
k = d["prop41_test"]
etas = list(d["by_eta"].keys())
mid = etas[len(etas) // 2]
sig = d["sigma_bar_per_horizon"]
pmin = min(v["AC-adaptive_minus_AC_IS_bps"]["p"] for v in d["by_eta"].values())
pmin_twap = min(v["TWAP_minus_AC_IS_bps"]["p"] for v in d["by_eta"].values())
enough = d["n_days"] >= 40


def ci(x):
    return f"{x[0]:.2f} (95\\% bootstrap interval $[{x[1]:.2f},{x[2]:.2f}]$)"


def eta_tex(e):
    m, ex = f"{float(e):.1e}".split("e")
    return f"{m}\\times10^{{{int(ex)}}}"


rows = []
for e, v in d["by_eta"].items():
    r = [f"${eta_tex(e)}$", f"{v['kappaT_AC']:.2f}"]
    for p in ["TWAP", "AC", "AC-adaptive"]:
        r.append(f"{v[p]['mean_impact_cost_bps']:.3f} / {v[p]['std_IS_bps']:.1f}")
    a = v["AC-adaptive_minus_AC_IS_bps"]
    r.append(f"{a['mean']:+.3f} ($p={a['p']:.2f}$)")
    rows.append(" & ".join(r) + r" \\")

macros = f"""\\newcommand{{\\marketdays}}{{{d['n_days']}}}
\\newcommand{{\\marketwindows}}{{{k['n_windows']}}}
\\newcommand{{\\marketkurtraw}}{{{k['excess_kurtosis_raw'][0]:.1f}}}
\\newcommand{{\\marketkurtscaled}}{{{k['excess_kurtosis_scaled_by_trailing_vol'][0]:.1f}}}
"""

status = ("" if enough else
          f"With only {d['n_days']} trading days this is a first check, not a backtest result: "
          "all intervals below are wide, and the section will be updated as the archive grows.")

section = f"""\\section{{A first look at E-mini futures data}}\\label{{sec:market}}

\\paragraph{{Data}} We use 1-minute bars of the front-month E-mini S\\&P~500 future (\\texttt{{ES=F}}) from Yahoo Finance, collected automatically by the pipeline in the code repository. The sample covers {d['n_days']} trading days from {d['first_day']} to {d['last_day']}. Within regular trading hours we take non-overlapping 30-minute windows starting at 10:00, 10:30, \\dots, 15:30 New York time ({k['n_windows']} windows); the first half hour of each day only initialises trailing volatility. Prices are normalised by the arrival price (the close of the preceding bar). {status}

\\paragraph{{Volatility level}} The average realized variance per window over the first half of the sample gives $\\bar\\sigma={sig:.4f}$ per 30 minutes, i.e.\\ about {sig*1e4:.0f} basis points. This is roughly an order of magnitude below the illustrative $\\sigma=0.02$ used in Sections~\\ref{{sec:control}}--\\ref{{sec:drl}}. With $\\lambda={d['lam']}$ and $\\eta={eta_tex(mid)}$, the implied $\\kappa T$ is {d['by_eta'][mid]['kappaT_AC']:.2f}, so the Almgren--Chriss schedule is much closer to TWAP than in Figure~\\ref{{fig:ac}}.

\\paragraph{{Test of Proposition~\\ref{{prop:kurtosis}}}} This test needs no impact assumption. For the Almgren--Chriss schedule we compute the price-risk part of the shortfall, $S=-\\sum_kI_k(P_{{k+1}}-P_k)$, in every window. Proposition~\\ref{{prop:kurtosis}} predicts positive excess kurtosis in $S$ when the volatility level varies across windows, and approximately Gaussian behaviour once each window is scaled by its volatility. We scale by the trailing 30-minute realized volatility known at the start of the window. The excess kurtosis of $S$ is {ci(k['excess_kurtosis_raw'])}; after scaling it is {ci(k['excess_kurtosis_scaled_by_trailing_vol'])}. The direction is the one predicted (Figure~\\ref{{fig:market}}, left){'' if enough else ', but the intervals overlap and the sample is too small for a firm conclusion'}.

\\paragraph{{Strategies}} Bars contain no fills, so temporary impact cannot be measured from them; we assume linear impact and report three values of $\\eta$ (Table~\\ref{{tab:market}}). Volatility is estimated on the first half of the days and strategies are evaluated on the remaining {d['n_test_windows']} windows. The differences in shortfall between the adaptive and static Almgren--Chriss rules are not statistically significant for any $\\eta$ (smallest $p={pmin:.2f}$; TWAP versus static AC: smallest $p={pmin_twap:.2f}$). The standard deviation of the shortfall, several basis points, dwarfs the differences between methods. Ranking strategies on market data will need many more windows and, for impact, fills from order-book data.

\\begin{{table}}[t]
\\centering
\\caption{{Out-of-sample results on E-mini 30-minute windows under assumed linear impact $\\eta$. Each strategy cell shows mean impact cost / standard deviation of the shortfall, both in basis points. The last column is the mean difference in shortfall (bps), adaptive minus static AC, with a paired $t$-test.}}
\\label{{tab:market}}
\\small
\\begin{{tabular}}{{lcccccc}}
\\toprule
$\\eta$ & $\\kappa T$ & TWAP & AC & AC-adaptive & Adaptive $-$ AC \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\textwidth]{{fig_backtest_bars}}
\\caption{{E-mini 1-minute bars, {d['first_day']} to {d['last_day']}. Left: normal Q--Q plot of the price-risk part of the Almgren--Chriss shortfall, raw and scaled by trailing volatility. Right: out-of-sample $\\mathbb E[\\text{{impact}}]+\\lambda\\Var[C]$ against the assumed impact coefficient.}}
\\label{{fig:market}}
\\end{{figure}}
"""
open(f"{out}/market_macros.tex", "w").write(macros)
open(f"{out}/market_section.tex", "w").write(section)
print(macros)
print(section[:1200])
