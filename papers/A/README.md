# Paper A: Fat tails in the cost of optimal execution: stochastic volatility, tail risk and intraday evidence

Target: *The North American Journal of Economics and Finance*. Experiments **A1–A9** in `../../experiments.yaml`.

| Section | Content | Experiment |
|---|---|---|
| 2 | Setting, Almgren–Chriss schedule | A1 |
| 3 | Heston kurtosis (Prop.), CVaR divergence (Prop.), rough volatility (Prop.), power-law impact | A1 |
| 4 | Intraday futures tails | A2 |
| 4.x | Impact calibrated to the square-root law (TWAP, VWAP, AC, adaptive AC, concave optimum) | A3 |
| 4.y | Source of the tails: horizon, time of day, jumps | A4–A6 |
| 4.z | Long sample (appears when `results/long/` exists) | A7 |

Generated files (do not edit by hand): `market_section.tex`, `market_macros.tex`, `robustness_section.tex`.
Build: `make pdfA` from the repository root.
