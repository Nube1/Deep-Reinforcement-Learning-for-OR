# Paper B: Execution games with permanent price impact: explicit equilibria, mean-field limit and benchmarks for reinforcement learning

Target: *SIAM Journal on Financial Mathematics* (alternative: *Mathematics and Financial Economics*). Experiments **B1–B5** in `../../experiments.yaml`.

| Section | Content | Experiment |
|---|---|---|
| 2 | Single-agent control problem, time consistency, discrete MDP | – |
| 3 | Nash equilibrium (Thm), cost of competition and faster selling (Prop), heterogeneous λ existence/uniqueness (Thm), mean-field limit (Thm) | B1, B6 |
| 4.1 | PPO in the single-agent problem under Heston volatility; exact optimum by DP | B2, B7 |
| 4.2 | PPO as a best-responder in the game | B3 |
| 4.3 | Learning dynamics: PPO fictitious play towards the equilibrium | B4 |
| 4.3 | Robustness over N and γ | B5 |

Build: `make pdfB` from the repository root.
