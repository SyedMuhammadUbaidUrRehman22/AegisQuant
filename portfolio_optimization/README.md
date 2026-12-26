# Portfolio Optimization

Stage 6 turns Stage 5's risk estimates into target weights for the 20 ETFs, using CVXPY and
Clarabel. It is being built in steps. So far only the contract and the evaluation rules exist, so
there is nothing to run yet.

- **`contracts.py`** fixes units, the objective, trading cost, solver scaling and leftover cash, and
  rejects impossible problems.
- **`evaluation/protocol.py`** locks the evaluation dates and numbers, explained in
  [`docs/stage_6_evaluation_protocol.md`](../docs/stage_6_evaluation_protocol.md).

Settings are in the `portfolio_optimization` section of `config/base.yaml`. Instruments and lookback
come from `monte_carlo`, so both stages estimate risk from the same data.
