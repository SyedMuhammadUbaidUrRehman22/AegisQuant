# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch blocks new
portfolios after a deep loss. It is being built in steps. So far the contract, the limits, the
evaluation rules and the risk measures exist, and there is nothing to run yet.

- **`contracts.py`** fixes units, VaR and CVaR, the format of a decision, and what a veto and the
  kill switch do. The outcome of a decision follows from its checks, so it cannot accept what a rule
  forbids.
- **`metrics/measures.py`** gives the VaR and CVaR of given weights by four methods. The one that
  decides takes what the weights would have returned in the past and rescales it to today's
  volatility. The other three only inform.
- **`metrics/kupiec.py`** tests whether a VaR is exceeded as often as its confidence level says.
- **`evaluation/protocol.py`** locks the evaluation dates, limits and numbers, explained in
  [`docs/stage_7_evaluation_protocol.md`](../docs/stage_7_evaluation_protocol.md).

The limits are in the `risk_engine` section of `config/base.yaml`.
