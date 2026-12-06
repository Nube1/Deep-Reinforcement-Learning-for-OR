# Optimal execution: exact benchmarks for deep reinforcement learning

Code for *Optimal Trade Execution with Stochastic Volatility and Strategic Interaction: Exact Benchmarks for Deep Reinforcement Learning* (Mahomane, Nuugulu, Mahlangu).

Every figure and number in the paper is produced by the scripts below. Nothing is typed in by hand, and no market data are used.

## Two papers, one library

Every result has an **experiment identifier** (A1–A7 for Paper A, B1–B5 for Paper B) registered in [`experiments.yaml`](experiments.yaml). Each entry gives the paper, the command, its outputs and whether it runs locally or in CI.

```bash
python scripts/run_experiment.py          # list all experiments
python scripts/run_experiment.py A4       # run one
make paperA && make pdfA                  # reproduce and build Paper A (papers/A)
make paperB && make pdfB                  # reproduce and build Paper B (papers/B)
```

Long experiments (B2, B4 for all N and seeds, B5) run in the **Experiments** workflow (Actions → Experiments → Run workflow), which commits only results and figures. Released versions are tagged `paperA-v*` and `paperB-v*`.

### Paper map

The code supports two companion papers:

| Paper | Scripts |
|---|---|
| **A. Fat tails in the cost of optimal execution** (theory of the shortfall distribution, intraday evidence, calibrated impact) | `make_figures.py` (AC, kurtosis, CVaR, rough vol, power impact), `fetch_bars.py`, `backtest_bars.py`, `impact_calibration.py`, `make_market_section.py <dir> A`, long-history workflow |
| **B. Execution games with permanent price impact** (Nash equilibrium, mean-field limit, RL benchmarks) | `make_figures.py` (game, heterogeneous Nash, MFG), `train_ppo.py`, `make_ppo_figures.py`, `train_ppo_game.py` |

## Reproduce

```bash
pip install -r requirements.txt
python scripts/make_figures.py          # Sections 3-5: AC solution, cost distributions, CVaR, rough vol, permanent-impact Nash game, MFG  (~30 s)
for s in 0 1 2; do python scripts/train_ppo.py --steps 1000000 --checkpoints 20 --seed $s; done   # ~6 min per seed on CPU
python scripts/make_ppo_figures.py      # Section 6 figures + results/ppo_table.json
python scripts/fill_paper_table.py path/to/manuscript_template.tex   # writes the PPO numbers into the paper
```

Outputs go to `figures/` (PNG and PDF) and `results/` (JSON summaries, evaluation arrays, trained models).

## Market data pipeline (intraday futures bars)

`.github/workflows/fetch-data.yml` runs `scripts/fetch_bars.py` on GitHub's runners every weekday. By default it covers ES, NQ, YM, RTY, CL and GC futures from Yahoo Finance and saves one file per day to `data/<SYMBOL>_<interval>/`. Each run fetches the last 7 days of 1-minute bars and the last 60 days of 5-minute bars. To backfill, start it by hand (Actions → "Fetch intraday futures bars" → Run workflow): this also walks back through the full ~30 days of 1-minute history Yahoo keeps. Yahoo's terms restrict redistributing its data; check them before making `data/` public.

`python scripts/backtest_bars.py --interval 5m` (and `--interval 1m`) replays 30-minute windows (10:00–16:00 New York time) for every instrument. Price paths are real; impact cannot be measured from bars, because they contain no fills. The script runs the impact-free test of Proposition 4.1 and an out-of-sample comparison of TWAP, AC and adaptive AC under linear impact.

`python scripts/impact_calibration.py` calibrates impact to the square-root law (cost ≈ Y·σ_D·√(Q/V_D)) from each contract's own daily volatility, daily volume and intraday volume profile. It then compares TWAP, linearised AC, adaptive AC and the optimum under |v|^{3/2} cost out of sample.

**Long history.** The *Long-history backtest (Dukascopy)* workflow (Actions → Run workflow) downloads 1-minute quotes for 2019–2025 for five markets with `dukascopy-node`. It converts them with `scripts/convert_dukascopy.py`, runs the backtest on the runner and commits only `results/long/` and `figures/long/`; raw prices are not committed. Dukascopy volume is tick volume, so this sample is used for the tail analysis only. `python scripts/make_market_section.py <paper_dir>` then rewrites the paper's market-data section from the results.

`python scripts/train_ppo_game.py` trains PPO as a best-responder in the permanent-impact game, against opponents who play the Nash equilibrium or Almgren–Chriss, and compares it with the exact best response.

## Layout

| Path | Contents |
|---|---|
| `execdrl/model.py` | Almgren–Chriss solution, power-law impact optimum, N-player Nash equilibrium with permanent price impact (closed form, heterogeneous BVP solver, exact discrete equilibrium for verification), mean-field solution, Heston and rough-volatility simulators, closed-form kurtosis formulas |
| `execdrl/env.py` | Finite-horizon execution environment (Gymnasium) and TWAP / AC / volatility-adaptive AC benchmarks |
| `scripts/` | Figure, training and table scripts |
| `archive/` | The original notebook, kept for the record. **Do not use it for results** (see below). |

## Units

Time is measured in units of the execution horizon (T = 1), and the arrival price is P0 = 1. With η = 2.5e-7, λ = 0.05 and σ = 0.02 this gives κT ≈ 8.94. Heston parameters (κ = 3.5, θ = 0.04, ξ = 0.3, ρ = −0.65) are per year. The CIR variance runs in calendar time over a 30-minute window and is rescaled so that E[σ_t²] = σ².

## Corrections relative to the original notebook (`archive/`)

The original notebook should not be used to support any claim in the paper:

* **Simulated "results".** The cells that produced the DRL-vs-AC trajectory figure, the statistical-analysis figure (DRL "30% better"), the multi-agent degradation figure, the learning-curve figure and the policy heatmap did not use a trained agent. They drew numbers from hand-written formulas, e.g. `drl_costs = gamma(..., base_cost*0.7)`. The "Paper Tables 1–6" cell prints typed-in constants.
* **Inconsistent units.** The AC figure used T in years (κT ≈ 0.001, which is essentially TWAP, with a rate of about 1.2e6), while the environment used minutes (κT ≈ 268, which is instant liquidation). As a result, the environment-based benchmarks printed an IS of 0.00 bps for both AC and DRL, a t-test of NaN, and 0.000 for every N in the multi-agent table.
* **Wrong Nash coefficient.** In the notebook's crowding game the symmetric open-loop Nash equilibrium has effective impact η + α(N+1)/(2N), not η + α (the planner's value). The paper has since replaced that reduced-form game with permanent price impact, where competition speeds liquidation up; the old functions remain in `execdrl/model.py` for reference.
* **Square-root impact.** Q(1−t/T)^{2/3} is not optimal. With λ = 0 the optimum is TWAP; with λ > 0 it is front-loaded and computed numerically.
* **Heavy tails.** With V0 fixed at θ, the excess kurtosis over 30 minutes is O(h), i.e. about 0. The reported 0.054 was Monte Carlo noise. Fat tails come from day-to-day variation of V0 (stationary law), which gives ≈ 3ξ²/(2κθ) = 0.96, in agreement with the closed form.
* **Rough volatility.** The original simulation produced identical kurtosis (−0.037) for every H. The corrected RFSV simulation matches the exact formula.
* **Hawkes / EFCP.** The original cell printed 0% for every N. This analysis has been dropped from the paper.
