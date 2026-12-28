# Portfolio Optimization

Stage 6 turns Stage 5's risk estimates into target weights for the 20 ETFs, using CVXPY and
Clarabel. It is being built in steps. So far it can build and solve the problem for one date, but
nothing stores the weights or runs it from a command yet.

- **`contracts.py`** fixes units, the objective, trading cost, solver scaling and leftover cash, and
  rejects impossible problems.
- **`estimates.py`** builds a problem from Stage 5's `calibrate_market`, the risk estimate that
  scenarios use too. By default, expected returns are those that make equal weight best at normal
  risk, and regimes can only raise risk. So weights move away from equal weight when regimes show
  more risk than normal, but calm markets do not add risk. If regimes are unusable, normal risk is
  used, and the reason and the regimes' age are reported.
- **`cvxpy_models/mean_variance.py`** solves a problem. Any solver status other than `optimal` is an
  error, never a portfolio.
- **`verification.py`** then checks with NumPy alone that no allowed portfolio is better, so a wrong
  formula is caught as well as a failed solve.
- **`evaluation/protocol.py`** locks the evaluation dates and numbers, explained in
  [`docs/stage_6_evaluation_protocol.md`](../docs/stage_6_evaluation_protocol.md).

Settings are in the `portfolio_optimization` section of `config/base.yaml`. Instruments and lookback
come from `monte_carlo`, so both stages estimate risk from the same data.
