"""Write Paper A's subsection on the source of the tails (experiments A4-A6)
from results/paperA_robustness.json.

Usage: python scripts/make_paperA_robustness_section.py papers/A
"""
import json
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "."
r = json.load(open("results/paperA_robustness.json"))
H, J, T, RF = r["A4_horizon"], r["A6_jumps"], r["A5_time_of_day"], r["A4_rough_fit"]


def ci(x):
    return f"{x[0]:.2f} $[{x[1]:.2f},{x[2]:.2f}]$"


ws = sorted(H, key=int)
rows = "\n".join(f"{w} & {H[w]['n']} & {ci(H[w]['long_run'])} & {ci(H[w]['ex_ante'])} & {ci(H[w]['realized'])} & "
                 f"{H[w]['heston_stationary']:.2f} & {H[w]['heston_fixed_v0']:.4f} & {RF['0.05']['predicted'][w]:.2f} \\\\" for w in ws)
lr = [H[w]["long_run"][0] for w in ws]
heston_flat = max(H[w]["heston_stationary"] for w in ws)
slots = sorted(T)
hi = max(slots, key=lambda s: T[s]["ex_ante"][0])
lo = min(slots, key=lambda s: T[s]["ex_ante"][0])
sig_slots = [s for s in slots if T[s]["ex_ante"][1] > 0]
pred = J["predicted_excess_kurtosis"]["1.0"]
emp, emp_nj = J["empirical_excess_kurtosis"], J["empirical_without_jump_windows"]

fomc_txt = (" The extreme 14:30 windows cluster on a few days and appear in several contracts at once; one of them coincides with the press conference after the Federal Open Market Committee meeting of 27--28 October 2026, which begins at 14:30."
            if hi == "14:30" else "")
ten_thin = T["10:00"]["ex_ante"][1] <= 0
ten_txt = (f" Scheduled releases at 10:00 do not produce fat tails in this sample: the 10:00 slot has excess kurtosis {ci(T['10:00']['ex_ante'])}. "
           "Announcements move the level of prices, which is absorbed in the arrival price, more than they create bursts inside the next half hour."
           if ten_thin else f" The 10:00 slot, when several scheduled releases occur, has excess kurtosis {ci(T['10:00']['ex_ante'])}.")
jumps_explain = pred > 0.5 * emp[0] or emp_nj[2] < emp[1]
jump_verdict = ("Jumps of this size and frequency could account for a substantial part of the excess kurtosis."
                if jumps_explain else
                f"Jumps of this size and frequency would produce excess kurtosis of only about {pred:.1f}, and removing the windows with a detected jump leaves the excess kurtosis at {ci(emp_nj)}. "
                "Jumps detectable at this frequency therefore explain little of the tails; the bursts are continuous, large moves in volatility within the window.")

tex = f"""
\\subsection{{Where do the tails come from?}}\\label{{sec:tailsource}}
Three further experiments locate the source of the tails. Each uses the windows of Section~\\ref{{sec:market}} and the price-risk term $S$ defined there.

\\paragraph{{Horizon (experiment A4)}} Proposition~\\ref{{prop:kurtosis}} predicts how kurtosis depends on the window length $h$. With the initial variance known, Heston volatility gives excess kurtosis of order $h$, essentially zero at these horizons. With the initial variance drawn from its stationary law, it gives about {heston_flat:.2f}, almost independent of $h$. Table~\\ref{{tab:horizon}} reports the empirical values for 15-, 30- and 60-minute windows. After scaling by long-run volatility, the excess kurtosis is between {min(lr):.1f} and {max(lr):.1f} at every horizon, several times the Heston value. Volatility known before the window is about as fat-tailed. Compound-Poisson jumps with a constant intensity would give excess kurtosis decreasing like $1/h$ (see below), which the data do not show either. Rough volatility produces a much flatter profile. Under the RFSV model with $V_0$ fixed (Proposition~\\ref{{prop:rough}}), $H=0.05$ and $\\nu$ fitted to the 30-minute ex-ante value predict {RF['0.05']['predicted']['15']:.1f} at 15 minutes and {RF['0.05']['predicted']['60']:.1f} at 60 minutes, against observed ex-ante values of {H['15']['ex_ante'][0]:.1f} and {H['60']['ex_ante'][0]:.1f}. The 15-minute value is matched; the 60-minute one is overstated, although its interval is wide. The fitted $\\nu={RF['0.05']['nu']:.1f}$ (time in years) is large, so we read this as qualitative support for rough, bursty volatility rather than as an estimate.

\\begin{{table}}[t]
\\centering
\\caption{{Experiment A4: excess kurtosis of the Almgren--Chriss price-risk term by window length (5-minute bars, pooled over contracts, 95\\% bootstrap intervals), against Heston (Proposition~\\ref{{prop:kurtosis}}, stationary and fixed $V_0$) and RFSV with $H=0.05$ fitted at 30 minutes.}}
\\label{{tab:horizon}}
\\small
\\begin{{tabular}}{{rrcccccc}}
\\toprule
$h$ (min) & Windows & Long-run & Ex-ante & Realized & Heston (S) & Heston (F) & RFSV \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\paragraph{{Time of day (experiment A5)}} Excess kurtosis after ex-ante scaling varies strongly across the twelve 30-minute slots, from {T[lo]['ex_ante'][0]:.1f} at {lo} to {T[hi]['ex_ante'][0]:.1f} at {hi} (Figure~\\ref{{fig:robust}}); the lower end of the bootstrap interval is above zero in {len(sig_slots)} of 12 slots.{fomc_txt}{ten_txt}

\\paragraph{{Jumps (experiment A6)}} For a deterministic schedule and a price with Brownian part and compound-Poisson jumps of intensity $\\nu$ per window and i.i.d.\\ centred sizes $J$, the cumulants of $\\int I\\,dP$ are $\\kappa_2=(\\sigma^2+\\nu\\E J^2)\\int I^2$ and $\\kappa_4=\\nu\\E J^4\\int I^4$, so the excess kurtosis is
\\begin{{equation}}\\label{{eq:jumpkurt}}
\\frac{{\\kappa_4}}{{\\kappa_2^2}}=\\frac{{3w^2}}{{\\nu}}\\,R,\\qquad w=\\frac{{\\nu\\E J^2}}{{\\sigma^2+\\nu\\E J^2}},\\quad R=\\frac{{T\\int_0^TI_t^4dt}}{{(\\int_0^TI_t^2dt)^2}},
\\end{{equation}}
for Gaussian jump sizes, where $w$ is the jump share of variance; with intensity proportional to $h$ it decreases like $1/h$. On 1-minute bars (30 returns per window) we split realized variance with bipower variation \\citep{{BNS2004}} and test each window for a jump with the ratio statistic of \\citet{{HuangTauchen2005}} at the 1\\% level. The test flags {100*J['share_windows_with_jump']:.1f}\\% of the {J['n_windows']} windows, and jumps account for {100*J['jump_share_of_variance']:.1f}\\% of total variance. {jump_verdict} The power of jump tests with 30 returns is limited, and very short-lived jumps can look like bursts at 1-minute resolution; tick data would sharpen this conclusion.

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\textwidth]{{fig_paperA_robustness}}
\\caption{{Left: excess kurtosis by window length (experiment A4) with Heston and RFSV predictions. Middle: by time of day, 30-minute windows, ex-ante scaling (A5). Right: distribution of the jump-test statistic on 1-minute bars (A6).}}
\\label{{fig:robust}}
\\end{{figure}}
"""
open(f"{out}/robustness_section.tex", "w").write(tex)
print(f"wrote {out}/robustness_section.tex; jumps_explain={jumps_explain}")
