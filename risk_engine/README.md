# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch blocks new
portfolios after a deep loss. It is being built in steps. The commands that follow the kill switch
daily and reset it are still missing.

```bash
python -m portfolio_optimization --as-of 2026-09-04T21:00:00Z
python -m risk_engine check --as-of 2026-09-04T21:00:00Z
```

The first command stores a portfolio and the second one judges it. It stores the decision, prints
the outcome, and logs each breach and warning with the measured value, the limit and the reason. Its
exit code is 0 for an accepted portfolio and 1 for a vetoed one.

- **Veto:** the portfolio is never bought, and the next one starts from the current holdings. A
  decision is final.
- **Order:** judge each portfolio before you optimize the next date. Stage 6 stops until then,
  because it cannot know what the strategy holds.
- **Changed data:** run both commands before the next ingestion. If a return changed in between, the
  second one stops with an error and the portfolio must not be executed.
- **Kill switch:** each check first follows what the strategy held at every close since its first
  purchase or its last reset. A trip blocks the portfolios of all strategies. Otherwise changing one
  setting would be a way around it.
- **Execution:** Stage 8 must call `require_accepted` in `service.py` before it trades a portfolio.
  It raises unless the portfolio was accepted.

The parts:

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
- **`service.py`, `cli.py`** join these for one date. A portfolio is judged with the data that it
  was made from. What the strategy holds follows from its accepted portfolios, prices and trading
  costs.
- **`evaluation/protocol.py`** locks the evaluation dates, limits and numbers, explained in
  [`docs/stage_7_evaluation_protocol.md`](../docs/stage_7_evaluation_protocol.md).

Tables: [`docs/stage_7_data_dictionary.md`](../docs/stage_7_data_dictionary.md). The limits are in
the `risk_engine` section of `config/base.yaml`.
