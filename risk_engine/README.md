# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch blocks new
portfolios after a deep loss. It is being built in steps. So far it can judge a portfolio and store
the decision, but there is no command to run yet.

- **`contracts.py`** fixes units, VaR and CVaR, the format of a decision, and what a veto and the
  kill switch do. The outcome of a decision follows from its checks, so it cannot accept what a rule
  forbids.
- **`metrics/measures.py`** gives the VaR and CVaR of given weights by four methods. The one that
  decides takes what the weights would have returned in the past and rescales it to today's
  volatility. The other three only inform.
- **`metrics/kupiec.py`** tests whether a VaR is exceeded as often as its confidence level says.
- **`limits.py`** judges given weights by every rule. The decision lists each check with the measured
  value, the limit and a reason that a person can read.
- **`kill_switch.py`** follows the value of the holdings from close to close. It trips when the
  drawdown is above its limit, and only a reset ends the block.
- **`artifacts.py`, `persistence.py`** (migration `20261228_09`) store each decision and each kill
  switch event once. A decision is final, a trip can be reset only once, and reading an edited row
  raises.
- **`evaluation/protocol.py`** locks the evaluation dates, limits and numbers, explained in
  [`docs/stage_7_evaluation_protocol.md`](../docs/stage_7_evaluation_protocol.md).

Tables: [`docs/stage_7_data_dictionary.md`](../docs/stage_7_data_dictionary.md). The limits are in
the `risk_engine` section of `config/base.yaml`.
