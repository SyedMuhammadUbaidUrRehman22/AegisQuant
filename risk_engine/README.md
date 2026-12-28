# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch blocks new
portfolios after a deep loss. It is being built in steps. So far only the contract, the limits and
the evaluation rules exist, so there is nothing to run yet.

- **`contracts.py`** fixes units, VaR and CVaR, the format of a decision, and what a veto and the
  kill switch do. The outcome of a decision follows from its checks, so it cannot accept what a rule
  forbids.
- **`evaluation/protocol.py`** locks the evaluation dates, limits and numbers, explained in
  [`docs/stage_7_evaluation_protocol.md`](../docs/stage_7_evaluation_protocol.md).

The limits are in the `risk_engine` section of `config/base.yaml`.
