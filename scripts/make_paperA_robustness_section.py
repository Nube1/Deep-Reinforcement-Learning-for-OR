"""Write Paper A's subsection on the source of the tails (experiments A4-A6)
from results/paperA_robustness.json.

Usage: python scripts/make_paperA_robustness_section.py papers/A
"""
import json
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "."
r = json.load(open("results/paperA_robustness.json"))
ident = json.load(open("results/paperA_identification.json"))
E = ident["A9_scheduled_announcements"]["long"]
CS = E["calendar_scaling"]
A8 = ident["A8_heston_estimated"]
FS, FL, GC = A8["short"]["pooled"], A8["long"]["pooled_ex_CL"], A8["long"]["GC"]
YM = A8["long"]["YM"]
hz = FS["trading"]["by_window_minutes"]
hl = sorted(e[c]["half_life_days"] for e in (FS, FL) for c in ("trading", "calendar"))
hl = (hl[0], hl[-1])


def rg(e, q):
    v = sorted(e[c][q][0] for c in ("trading", "calendar"))
    return f"{v[0]:.1f} to {v[1]:.1f}"


def fit_block(name, e):
    rr = [f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}}}} \\\\",
          f"Data & & {e['data']['long_run']:.1f} & {e['data']['ex_ante']:.1f} & {e['data']['realized']:.2f} \\\\"]
    for c, lab in (("trading", "Fitted, trading hours"), ("calendar", "Fitted, calendar time")):
        f, b = e[c], e[c]["bootstrap_95"]
        rr.append(f"{lab} & {f['half_life_days']:.1f} & " + " & ".join(f"{f[q][0]:.1f} $[{b[q][0]:.1f},{b[q][1]:.1f}]$" for q in ("long_run", "ex_ante")) + f" & {f['realized'][0]:.2f} \\\\")
    return "\n".join(rr)


fit_rows = fit_block("Two months, six contracts", FS) + "\n\\midrule\n" + fit_block("Seven years, without crude oil", FL)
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
                "Jumps detectable at this frequency therefore explain little of the tails; the bursts look like continuous, large moves in volatility.")

tex = f"""
\\subsection{{Where do the tails come from?}}\\label{{sec:tailsource}}
Four further experiments examine the source of the tails. Unless stated otherwise, each uses the windows of Section~\\ref{{sec:market}} and the price-risk term $S$ defined there.

\\paragraph{{Horizon (experiment A4)}} Proposition~\\ref{{prop:kurtosis}} predicts how kurtosis depends on the window length $h$. With the initial variance known and the representative parameters, Heston volatility gives excess kurtosis of order $h$, essentially zero at these horizons. With the initial variance drawn from its stationary law, it gives about {heston_flat:.2f}, almost independent of $h$. Table~\\ref{{tab:horizon}} reports the empirical values for 15-, 30- and 60-minute windows. After scaling by long-run volatility, the excess kurtosis is between {min(lr):.1f} and {max(lr):.1f} at every horizon, several times the value under the representative Heston parameters. Volatility known before the window is about as fat-tailed. Compound-Poisson jumps with a constant intensity would give excess kurtosis decreasing like $1/h$ (see below), which the data do not show either. Rough volatility produces a much flatter profile. Under the RFSV model with $V_0$ fixed (Proposition~\\ref{{prop:rough}}), $H=0.05$ and $\\nu$ fitted to the 30-minute ex-ante value predict {RF['0.05']['predicted']['15']:.1f} at 15 minutes and {RF['0.05']['predicted']['60']:.1f} at 60 minutes, against observed ex-ante values of {H['15']['ex_ante'][0]:.1f} and {H['60']['ex_ante'][0]:.1f}. The 15-minute value is matched; the 60-minute one is overstated, although its interval is wide. The fitted $\\nu={RF['0.05']['nu']:.1f}$ (time in years) is large, and we use the fit only to compare the shape of the horizon profile.

\\begin{{table}}[t]
\\centering
\\caption{{Experiment A4: excess kurtosis of the Almgren--Chriss price-risk term by window length (5-minute bars, pooled over contracts, 95\\% bootstrap intervals), against Heston (Proposition~\\ref{{prop:kurtosis}}, stationary and fixed $V_0$) and RFSV with $H=0.05$ fitted at 30 minutes.}}
\\label{{tab:horizon}}
\\small\\setlength{{\\tabcolsep}}{{3.5pt}}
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

\\paragraph{{Scheduled announcements (experiment A9)}} Some bursts can be placed on a calendar before the day starts. In the long sample we flag the windows that contain a scheduled Federal Open Market Committee statement (14:00), the press conference that follows (14:30) or the release of the minutes (14:00, three weeks later), and, for crude oil, the weekly petroleum status report (Wednesdays, 10:30). These are {100*E['share_flagged']:.1f}\\% of the {E['n_windows']:,} windows. Their realized variance is a median {E['median_burst_flagged']:.1f} times the ex-ante estimate, against {E['median_burst_other']:.1f} in the other windows, and they carry {100*E['share_of_fourth_moment_flagged']:.0f}\\% of the fourth moment of the ex-ante-scaled term. Most of the tail nevertheless lies elsewhere: without the flagged windows the excess kurtosis is {ci(E['ex_ante_without_flagged'])}, against {E['ex_ante_all'][0]:.2f} with them, and {100*(1-E['share_of_top1pct_flagged']):.0f}\\% of the 1\\% most extreme windows are not flagged. If the variance multiplier of each event type is estimated on the first half of the sample and used to correct the ex-ante estimate in the second half, the excess kurtosis there falls from {ci(CS['ex_ante'])} to {ci(CS['ex_ante_calendar_aware'])}. A calendar of these events improves the risk estimate but does not remove the tails. Other releases, such as inflation and employment data, are published before 10:00 and are not covered.

\\subsection{{A Heston model fitted to the data}}\\label{{sec:fitted}}
The value of about 1 used so far rests on representative parameters. Experiment A8 estimates them instead. For each contract we take the daily mean of the 30-minute realized variances, divide it by its sample mean, and match two moments: its variance and its correlation with the next day. Both are corrected for the sampling error of realized variance and for the averaging of a mean-reverting variance over the day. The data do not say how variance evolves overnight, so we fit two versions, one in which it moves only during trading hours and one in which it moves in calendar time. We then simulate each fitted model with $\\rho=0$ and apply the three scalings of Section~\\ref{{sec:market}} to the simulated orders, with the same six-hour ex-ante estimate. In the long sample crude oil is excluded from the pooled fit, because its moments are dominated by April 2020.

\\begin{{table}}[t]
\\centering
\\caption{{Experiment A8: excess kurtosis of the Almgren--Chriss price-risk term for 30-minute windows, in the data and under Heston models fitted to daily realized variance. Half-life of variance in days. In brackets: 95\\% bootstrap intervals that resample trading days and refit the model.}}
\\label{{tab:fitted}}
\\small\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lcccc}}
\\toprule
 & Half-life & Long-run & Ex-ante & Realized \\\\
\\midrule
{fit_rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Table~\\ref{{tab:fitted}} changes the comparison in three ways. First, the fitted variance reverts with a half-life of {hl[0]:.1f} to {hl[1]:.1f} days, against about 50 trading days under the representative parameters, and it is more dispersed. The implied excess kurtosis rises accordingly. In the two-month sample it is {rg(FS,'long_run')} after long-run scaling, which is most of the {FS['data']['long_run']:.1f} in the data. In the seven-year sample it is {rg(FL,'long_run')}, against {FL['data']['long_run']:.1f} in the data. Second, fast reversion explains why ex-ante scaling does not remove the tails: the variance of the preceding six hours is already partly out of date when the order is executed. In the long sample the fitted models leave {rg(FL,'ex_ante')} after ex-ante scaling, against {FL['data']['ex_ante']:.1f} in the data. In the short sample they leave only {rg(FS,'ex_ante')}, against {FS['data']['ex_ante']:.1f}, so a part of the tails there is not accounted for. Third, scaling by realized volatility brings the excess kurtosis to about {FS['trading']['realized'][0]:.1f} under every fitted model, as in the data. That scaling therefore cannot tell the models apart. Nor can the horizon: between 15 and 60 minutes the ex-ante-scaled value moves only from {hz['15']['ex_ante']:.1f} to {hz['60']['ex_ante']:.1f} under the fitted trading-hours model, so the flat profile of Table~\\ref{{tab:horizon}} is consistent with fast Heston volatility as well as with rough volatility.

The agreement has limits. The fit uses two moments, the intervals are wide because a few turbulent weeks dominate the dispersion, and it is not uniform across contracts: for gold in the long sample the fitted models give {rg(GC,'ex_ante')} after ex-ante scaling, against {GC['data']['ex_ante']:.1f} in the data, whereas for the Dow future (YM) they give {rg(YM,'ex_ante')}, against {YM['data']['ex_ante']:.1f} (Supplement, Table~S7). A half-life of about a day cannot describe volatility over months, where volatility is known to persist, so the fitted model is a description of intraday risk and not of volatility in general. The conclusion we draw is about parameters: values taken from longer horizons understate the tails of execution costs several times, and values fitted to intraday variance remove most of that gap, though not all of it in every contract.
"""
open(f"{out}/robustness_section.tex", "w").write(tex)
print(f"wrote {out}/robustness_section.tex; jumps_explain={jumps_explain}")
