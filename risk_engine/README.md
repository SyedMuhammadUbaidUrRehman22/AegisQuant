# Risk Engine

Stage 7 judges every portfolio that Stage 6 stores and can veto it. A kill switch blocks new
portfolios after a deep loss, until a person resets it.

```bash
python -m risk_engine monitor --as-of 2026-09-04T21:00:00Z
python -m portfolio_optimization --as-of 2026-09-04T21:00:00Z
python -m risk_engine check --as-of 2026-09-04T21:00:00Z
python -m risk_engine reset --as-of 2026-09-04T21:00:00Z --person "A. Person" --reason "Reviewed"
```

| Command | Run it | What it does | Exit code 1 |
| --- | --- | --- | --- |
| `monitor` | every day, once the new returns are stored | shows what is held and how far it has fallen, and trips the kill switch | while the switch blocks |
| `check` | after each new portfolio | judges the portfolio and stores the decision | for a veto |
| `reset` | once a person has reviewed the loss | ends the block | only for an error |

Each one prints a line of JSON. Breaches and warnings are also logged, with the measured value, the
limit and the reason. A command that cannot do its work prints no JSON and stops with an error,
which is exit code 1 too.

- **Veto:** the portfolio is never bought, and the next one starts from the current holdings. A
  decision is final.
- **Order:** judge each portfolio before you optimize the next date. Stage 6 and `monitor` stop
  until then, because they cannot know what the strategy holds.
- **Changed data:** judge a portfolio before the next ingestion. If a return changed in between, the
  portfolio is vetoed, and the strategy waits for its next date.
- **Kill switch:** it trips at the first close at which the holdings are more than 15% below their
  peak. `monitor` and `check` follow every close since the first purchase or the last reset, so they
  find a loss even if nothing ran on that day. Nothing is sold.
- **All strategies:** a trip blocks the portfolios of every strategy. Otherwise changing one setting
  would be a way around it.
- **Reset:** look at `monitor` first, because it shows how large the loss is by now. The name and
  the reason are stored for good, but nothing proves the name until there are logins (Stage 10).
  From the reset on, drawdown is counted anew, and old vetoes stay.
- **Several trips:** if several strategies have tripped, each trip needs its own reset. Choose one
  with `--trip` and its `trip_key` from `monitor`.
- **Execution:** Stage 8 must call `require_accepted` in `service.py` before it trades a portfolio.
  It raises unless the portfolio was accepted.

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
- **`artifacts.py`, `persistence.py`** (migrations `20261228_09` and `20261228_10`) store each
  decision and each kill switch event once. A decision is final, a trip can be reset only once, and
  reading an edited row raises.
- **`service.py`, `cli.py`** join these for one date. What the strategy holds follows from its
  accepted portfolios, prices and trading costs.
- **`evaluation/`** follows the protocol. `protocol.py` locks its dates, limits and numbers,
  `coverage.py` compares the VaR of each close with the next loss, `replay.py` follows a strategy
  with or without the engine, and `report.py` runs everything.

Tables: [`docs/stage_7_data_dictionary.md`](../docs/stage_7_data_dictionary.md). The limits are in
the `risk_engine` section of `config/base.yaml`.
