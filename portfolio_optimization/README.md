# Portfolio Optimization

Stage 6 turns Stage 5's risk estimates into target weights for the 20 ETFs, using CVXPY and
Clarabel.

```bash
python -m portfolio_optimization --as-of 2026-09-04T21:00:00Z
```

This solves, checks and stores the portfolio for the last session completed by `--as-of`, and prints
its weights. Run Stage 2 for that date first, and Stage 3 too: without usable regimes the portfolio
is still stored, at normal risk, and a warning says why.

- **Holdings:** each portfolio starts from what the simulated account of the
  [execution engine](../execution_engine/README.md) really holds at that close, with its cash. If
  the account is 97% invested, the other 3% is bought from cash, which costs one side of the trade
  instead of two. If nothing is held, for example before the first purchase, trading costs do not
  count. Run `python -m execution_engine settle` for the date first. Otherwise the command stops,
  because the holdings are unknown.
- **Order:** run dates in order and one at a time, and judge each portfolio with
  `python -m risk_engine check` before the next date. Running a date again adds nothing. An earlier
  date, a date after a portfolio that was not judged, or a stored date whose data has changed since
  stops with an error and stores nothing.
- **New strategies:** changing a setting, the ETF list or the regime configuration starts a new
  strategy. It trades in the same account, so it starts from what is held now. Sell an ETF before
  you remove it from the list. While the account holds one that is not on the list, this command
  and the risk engine stop with an error. Put it back on the list to go on.

```bash
python -m portfolio_optimization.evaluation
```

This runs the evaluation, whose rules were fixed in advance in the
[protocol](../docs/stage_6_evaluation_protocol.md). It takes about a minute, only reads the database
and writes its report to `data/reports/stage_6/`. Regimes made no clear difference compared with a
moving average of recent risk; see the [results](../docs/stage_6_evaluation_results.md).

The parts:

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
- **`artifacts.py`, `persistence.py`** (migration `20261228_08`) store each portfolio once, with the
  problem it solves and the regimes' status. Saving the same run again adds nothing. Weights that
  are not the best allowed, such as those of a failed solve, are refused on saving and on loading.
- **`service.py`, `cli.py`** join these for one date.
- **`evaluation/`** follows the protocol. `protocol.py` locks its dates and numbers, `strategies.py`
  defines the seven strategies, `simulation.py` holds a portfolio from trade to trade with costs,
  `measures.py` has the Sharpe ratio and its bootstrap test, and `report.py` runs everything.

Tables: [`docs/stage_6_data_dictionary.md`](../docs/stage_6_data_dictionary.md). Settings are in the
`portfolio_optimization` section of `config/base.yaml`. Instruments and lookback
come from `monte_carlo`, so both stages estimate risk from the same data.
