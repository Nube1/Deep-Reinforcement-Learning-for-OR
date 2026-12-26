# Optimal execution: tail risk, execution games and reinforcement-learning benchmarks

[![Tests](https://github.com/Nube1/Deep-Reinforcement-Learning-for-OR/actions/workflows/tests.yml/badge.svg)](https://github.com/Nube1/Deep-Reinforcement-Learning-for-OR/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, results and LaTeX sources for two companion papers by R. R. M. Mahomane and S. M. Nuugulu:

* **Paper A.** *Fat Tails in the Cost of Optimal Execution: Stochastic Volatility, Tail Risk and Intraday Evidence* ([`papers/A`](papers/A)). It gives the closed-form excess kurtosis of the implementation shortfall under Heston volatility, CVaR understatement by a variance-matched Gaussian, and rough volatility. Evidence comes from intraday futures and a seven-year sample, with impact calibrated to the square-root law.
* **Paper B.** *Execution Games with Permanent Price Impact: Explicit Equilibria, Mean-Field Limit and Benchmarks for Reinforcement Learning* ([`papers/B`](papers/B)). It proves existence and uniqueness of the Nash equilibrium and quantifies the cost of competition. It derives the mean-field limit, and measures PPO against exact best responses, against learning dynamics and against the exact optimum under Heston volatility.

Every number and figure in both papers is produced by the code here. Nothing is typed in by hand.

## Quick start

```bash
pip install -r requirements.txt
make test            # checks of the closed-form results (seconds)
make pdfA pdfB       # build both papers from the committed results (needs a LaTeX installation)
make paperA paperB   # regenerate the fast results and the generated LaTeX sections
make list            # list all experiments
```

## Experiments

Each result has an identifier, registered in [`experiments.yaml`](experiments.yaml) with its command, outputs and run location. `python scripts/run_experiment.py <ID>` runs one.

| ID | Paper | What | Runs |
|---|---|---|---|
| A1 | A | Shortfall distribution: Heston kurtosis, CVaR ratio, rough volatility, power-law impact | local, ~30 s |
| A2 | A | Tails of execution risk in six intraday futures (Yahoo, 30-min windows) | needs raw bars |
| A3 | A | Impact calibrated to the square-root law; TWAP, VWAP, linearised AC, adaptive AC, concave optimum | needs raw bars |
| A4–A6 | A | Source of the tails: horizon, time of day, jumps | local, from committed results |
| A7 | A | Long sample 2019–2025 (Dukascopy, five markets) | CI: *Long-history backtest* |
| A8 | A | Heston parameters estimated from daily realized variance, against the data | local, ~5 min, from committed results |
| A9 | A | Scheduled announcements (FOMC, petroleum report) and the volatility bursts; the FOMC dates in `calendars/` still need checking against the Federal Reserve calendar | local, from committed results |
| B1 | B | Permanent-impact game: Nash equilibrium, heterogeneous risk aversion, mean-field limit | local, ~30 s |
| B2 | B | PPO in the single-agent problem under Heston volatility | CI: *Experiments* |
| B3 | B | PPO as a best-responder in the game | local, ~1 h |
| B4 | B | Learning dynamics: PPO fictitious play towards the equilibrium | CI: *Experiments* |
| B5, B5b | B | Robustness over N and γ; action-parametrisation fix | CI / local |
| B6 | B | Game checks and sensitivity: conditioning, cost of competition vs κT, mean-field cost | local, ~1 min |
| B7 | B | Exact optimum of the Heston learning problem (1-D Riccati recursion) vs PPO | local, ~1 min |
| B8 | B | Closed-form cost ratio, unequal sizes, discrete against continuous objective, adaptive rule under faster variance | local, seconds |

The CI workflows (Actions → *Experiments*, *Long-history backtest (Dukascopy)*) commit only results and figures.

## Data

Raw market data are **not** included.
* **Yahoo bars (A2, A3).** Yahoo's terms restrict redistribution. Download them into `data/` with `python scripts/fetch_bars.py --interval 5m --days 60` (and `--interval 1m --days 7`), or with the manual workflow *Fetch intraday futures bars*, which keeps them as a 90-day artifact. Yahoo serves only the last 60 days, so a rerun uses a newer sample than the papers. The papers use 5-minute bars from 25 September to 4 December 2026 and 1-minute bars from 9 November to 4 December 2026.
* **Dukascopy quotes (A7).** Downloaded and processed on the build server; only results are committed.

The derived per-window statistics that the papers use are committed in `results/` (`backtest_windows_*.csv.gz`). They contain normalised shortfall terms and variance estimates, not prices, so A4–A6 and the generated paper sections can be rebuilt without raw data.

## Layout

| Path | Contents |
|---|---|
| `execdrl/model.py` | Almgren–Chriss solution, concave-impact optimum, Heston and RFSV simulators and kurtosis formulas, permanent-impact game (closed form, heterogeneous solvers, discrete equilibrium, best response, mean-field limit) |
| `execdrl/env.py` | Single-agent execution environment (Gymnasium) and TWAP / AC / adaptive-AC benchmarks |
| `execdrl/game_env.py` | One trader against N−1 opponents under permanent impact |
| `scripts/` | Experiments, data download and conversion, generators of the LaTeX sections |
| `results/`, `figures/` | Committed outputs (JSON, compressed CSV, trained PPO models, PDF/PNG figures) |
| `papers/A`, `papers/B` | LaTeX sources; `market_*.tex`, `robustness_section.tex` and `learning_dynamics.tex` are generated |
| `tests/` | Fast checks of the theory, run on every push |

## Conventions

Time is measured in units of the execution horizon (T = 1), and the arrival price is P0 = 1. A shortfall of x price units on Q contracts is 10⁴·x/Q basis points. The illustrative parameters η = 2.5·10⁻⁷, λ = 0.05 and σ = 0.02 give κT ≈ 8.94. Heston parameters (κ = 3.5, θ = 0.04, ξ = 0.3, ρ = −0.65) are per year, and the CIR variance runs in calendar time over a 30-minute window.

## Citation and licence

Please cite the relevant paper; software metadata are in [`CITATION.cff`](CITATION.cff). The code is released under the [MIT licence](LICENSE).
