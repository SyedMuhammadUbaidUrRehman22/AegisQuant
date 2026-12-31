# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch halts trading
after a deep loss, until a person decides that it may go on and every condition is met.

```bash
python -m risk_engine monitor --as-of 2026-09-04T21:00:00Z
python -m portfolio_optimization --as-of 2026-09-04T21:00:00Z
python -m risk_engine check --as-of 2026-09-04T21:00:00Z
python -m risk_engine reset --as-of 2026-09-04T21:00:00Z --person "A. Person" --reason "Reviewed" \
  --confirm "RESUME TRADING"
```

| Command | Run it | What it does | Exit code 1 |
| --- | --- | --- | --- |
| `monitor` | every day, after `python -m execution_engine settle` | shows what the account holds, how far it has fallen and the trading state, trips the kill switch, and then cancels the open orders that it forbids | while trading is blocked |
| `check` | after each new portfolio | judges the portfolio and stores the decision | for a veto |
| `reset` | once the cause of a halt is gone | lets trading go on, if every condition is met | if one is not met |

Each one prints a line of JSON. Breaches and warnings are also logged, with the measured value, the
limit and the reason. A command that cannot do its work prints no JSON and stops with an error,
which is exit code 1 too. A missing or misspelled option is exit code 2.

- **Veto:** the portfolio is never bought, and the next one starts from the current holdings. A
  decision is final.
- **What is held** is the real, simulated account of the
  [execution engine](../execution_engine/README.md), with its cash. It must be settled up to the
  same close. Otherwise all three commands stop, because nobody knows what it holds. Before the
  account is opened, nothing is held.
- **Order:** judge each portfolio before you optimize the next date. Stage 6 stops until then.
- **Changed data:** judge a portfolio before the next ingestion. If a return changed in between, the
  portfolio is vetoed, and the strategy waits for its next date.
- **Kill switch:** it trips at the first close at which the account is more than 15% below its peak.
  Every close since the account was opened or last reset is followed, so a loss is found even if
  nothing ran on that day. `settle` follows it too, before the next session can fill an order.
- **A trip sells nothing.** It halts trading and vetoes every new portfolio. The next `settle`
  cancels the open orders of the last one. What a person can do then is described in the
  [execution engine](../execution_engine/README.md).
- **All strategies** trade in the same account, so a trip blocks them all. Changing a setting is no
  way around it.
- **Recovery:** `reset` ends every halt, whether the kill switch, a person, a liquidation or books
  that differ caused it. Use the last settled close as the date. These conditions must be met:
  - Each open trip is resolved: the drawdown is back at 15% or below, or the one-day VaR of the
    account is at most 1.25%. The second way is needed because a drawdown never recovers after a
    full sale. It is also the only way for a trip from before the account was opened.
  - What is held is within the limits on VaR, weights and regimes.
  - Our books match the broker's, and no emergency liquidation is running. No command repairs
    books that differ.
- **If a condition is not met,** nothing changes, and `reset` lists each one with its reason.
- **After a recovery,** drawdown is counted anew, so the account can fall another 15% before the
  next trip. All open trips are reset at once. Old vetoes stay. The name and the reason are stored
  for good, but nothing proves the name until there are logins (Stage 10).

```bash
python -m risk_engine.evaluation
```

This runs the evaluation, whose rules were fixed in advance in the
[protocol](../docs/stage_7_evaluation_protocol.md). It takes about two minutes, only reads the
database and writes its report to `data/reports/stage_7/`. It refuses other returns than those that
the protocol names. The VaR passed its test. The limits and the kill switch hardly changed the
losses in crises, because they block trades and sell nothing; see the
[results](../docs/stage_7_evaluation_results.md).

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
- **`account.py`** says what this package needs to know about the account: its value at every close,
  its positions and its cash.
- **`trading_state.py`** has the three states `active`, `halted` and `liquidating`, and what leads
  from one to another. **`recovery.py`** has the conditions of a recovery.
- **`exposure.py`** measures the risk in dollars and checks that a sale can only lower it.
- **`artifacts.py`, `persistence.py`** (migrations `20261228_09`, `20261228_10`, `20261231_11`)
  store each decision and each kill switch event once, and the log of the trading state. A
  decision is final and a trip can be reset only once. The database refuses to change or delete
  these rows, and reading an edited one raises.
- **`service.py`, `cli.py`** join these for one date. Only the evaluation assumes that every
  accepted portfolio was bought in full.
- **`evaluation/`** follows the protocol. `protocol.py` locks its dates, limits and numbers,
  `coverage.py` compares the VaR of each close with the next loss, `replay.py` follows a strategy
  with or without the engine, and `report.py` runs everything.

Tables: [`docs/stage_7_data_dictionary.md`](../docs/stage_7_data_dictionary.md), and
[`docs/stage_8_data_dictionary.md`](../docs/stage_8_data_dictionary.md) for the trading state. The
limits are in the `risk_engine` section of `config/base.yaml`.
