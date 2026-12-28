# Stage 7 Evaluation Results

Measured on 2026-12-28 with `python -m risk_engine.evaluation`, by the rules of the
[protocol](stage_7_evaluation_protocol.md), which were fixed before any VaR was computed. The risk
engine, its limits and the evaluation were not changed after the results were known.

## Is the deciding VaR right?

**Consistent with 1%.**

| Losses | Above the VaR | Expected | The test accepts | p-value |
| --- | --- | --- | --- | --- |
| 3,486 | 39 | 34.9 | 24 to 46 | 0.489 |

These are the losses of `regime` from 2013-01-07 to 2026-11-13. The result does not prove that
the VaR is exactly right: if the true rate were 1.3%, the test would miss it more often than not.

The test only counts breaches. The description shows two weaknesses that it cannot see:

- **Breaches come together.** Five of the 39 fell within 14 sessions of the COVID crash, from
  2020-02-24 to 2020-03-12. If breaches were independent, the worst 21 sessions would have 2 or 3 of
  them in 96% of cases. When a crash begins, the VaR is too low for some days.
- **Losses above the VaR were a little larger than CVaR.** They were 1.89% on average, and the CVaR
  of the same days was 1.76%.

## Four methods compared

This is description, not a test.

**At 99%**, where 34.9 breaches are expected:

| Method | Breaches | Calm, 2017 | COVID crash | Rate hikes, 2022 | Most in 21 sessions | Average loss on these days | Average CVaR of these days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `scaled_historical` | 39 | 1 | 5 | 1 | 5 | 1.89% | 1.76% |
| `historical` | 30 | 0 | 10 | 4 | 8 | 2.22% | 2.00% |
| `parametric` | 32 | 0 | 7 | 2 | 7 | 2.22% | 1.65% |
| `monte_carlo` | 31 | 0 | 7 | 2 | 7 | 2.25% | 1.72% |

**At 95%**, where 174.3 breaches are expected:

| Method | Breaches | Calm, 2017 | COVID crash | Rate hikes, 2022 | Most in 21 sessions | Average loss on these days | Average CVaR of these days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `scaled_historical` | 184 | 11 | 8 | 13 | 8 | 1.19% | 1.17% |
| `historical` | 150 | 0 | 18 | 32 | 11 | 1.29% | 1.27% |
| `parametric` | 83 | 1 | 11 | 12 | 9 | 1.60% | 1.29% |
| `monte_carlo` | 79 | 1 | 11 | 11 | 9 | 1.63% | 1.32% |

- **At 99%** all four are close to the expected number.
- **Historical VaR** reacts slowly, because every session counts the same. It was exceeded on 10 of
  the 51 days of the crash, twice as often as the deciding VaR.
- **Parametric and Monte Carlo VaR** assume Gaussian returns, and their covariance stays at normal
  risk when markets are calm. At 95% they were exceeded only half as often as expected, but the
  losses above their 99% VaR were about a third larger than their CVaR. They are too high for
  ordinary days and too low for extreme ones.

## What do the limits and the kill switch do?

**They block trades in every crisis, but they hardly change the losses.** The worst drawdown changed
by one percentage point at most. Nothing is sold after a veto or a trip, so the old holdings fall
with the market.

Each cell shows the value without the engine and then with it. Only the whole time is per year. The
run through 2008 goes from 2008-01-07 to 2009-06-05.

| Strategy | Period | Return | Volatility | Worst drawdown | Turnover |
| --- | --- | --- | --- | --- | --- |
| `regime` | whole time, per year | 6.8% → 7.0% | 8.7% → 8.7% | -19.5% → -19.5% | 42% → 34% |
| `regime` | COVID crash | -11.6% → -11.5% | 26.5% → 26.7% | -19.5% → -19.5% | 24% → 15% |
| `regime` | 2022 | -8.1% → -8.3% | 10.2% → 10.2% | -14.0% → -14.1% | 37% → 34% |
| `equal_weight` | whole time, per year | 8.6% → 8.5% | 11.3% → 11.1% | -27.8% → -26.8% | 18% → 15% |
| `equal_weight` | 2008 | -17.9% → -17.9% | 28.1% → 26.9% | -40.8% → -40.2% | 48% → 31% |
| `equal_weight` | COVID crash | -15.4% → -14.2% | 45.5% → 43.0% | -27.8% → -26.8% | 7% → 0% |
| `equal_weight` | 2022 | -8.5% → -9.3% | 15.7% → 15.5% | -17.0% → -17.4% | 24% → 8% |

The kill switch tripped six times:

| Strategy | Tripped | Drawdown at that close | Reset |
| --- | --- | --- | --- |
| `regime` | 2016-01-20 | 15.3% | 2016-05-05 |
| `regime` | 2020-03-12 | 15.5% | 2020-07-08 |
| `equal_weight` | 2020-03-12 | 20.3% | 2020-07-08 |
| `equal_weight` | 2022-09-23 | 15.7% | 2023-01-06 |
| `equal_weight` in 2008 | 2008-09-17 | 15.7% | 2009-01-02 |
| `equal_weight` in 2008 | 2009-02-27 | 15.4% | not before the end |

- **Crises:** as the protocol expected, both switches tripped in the COVID crash, and in 2022 only
  that of equal weight. The highest drawdown of `regime` on a decision date of 2022 was 11.6%, which
  is a warning.
- **2016:** `regime` also tripped outside the three crises, by a small margin.
- **Vetoes:** the engine vetoed 10 of 166 portfolios of `regime`, 25 of 166 of equal weight, and 6
  of 17 in 2008. No limit on weights or regimes was ever broken.
- **Exception:** four portfolios above the VaR limit were accepted, because they reduce risk:
  `regime` on 2020-03-09, 2025-04-11 and 2026-02-12, and equal weight on 2020-12-04.

| Strategy | Limit that was broken | Vetoed on |
| --- | --- | --- |
| `regime` | VaR, 4 times | 2020-08-06, 2022-10-06, 2022-11-04, 2022-12-06 |
| `regime` | kill switch, 4 times | 2016-02-04, 2016-03-07, 2016-04-06, 2020-06-08 |
| `regime` | both, 2 times | 2020-04-07, 2020-05-07 |
| `equal_weight` | VaR, 19 times | 2015-09-03, 2015-10-05, 2016-02-04, 2019-01-07, 2020-03-09, 2020-07-08, 2020-08-06, 2020-10-06, 2020-11-04, 2021-03-09, 2022-05-06, 2022-06-07, 2022-07-08, 2022-08-08, 2022-09-07, 2023-01-06, 2025-04-11, 2025-05-13, 2026-02-12 |
| `equal_weight` | both, 6 times | 2020-04-07, 2020-05-07, 2020-06-08, 2022-10-06, 2022-11-04, 2022-12-06 |
| `equal_weight` in 2008 | kill switch, 6 times | 2008-10-02, 2008-10-31, 2008-12-02, 2009-03-05, 2009-04-03, 2009-05-05 |

**Added afterwards**, to explain these results:

- In 2008 the switch tripped at 15.7%, and the drawdown then grew to 37.8% by 2008-11-20. Blocking
  alone does not limit a loss. Whether a trip should also sell is a decision for Stage 8.
- In 2020 equal weight tripped only at 20.3%, because it lost 7.0% on that day alone. Its drawdown
  the evening before was still under 15%. A limit that is checked at the close cannot stop a loss at
  exactly 15%.

## Exit test

**Passed.** Two tests in
[`test_stage7_service.py`](../tests/integration/test_stage7_service.py) show the whole chain on
PostgreSQL:

- `test_a_vetoed_portfolio_is_never_bought`: a weight above the engine's own limit leads to a stored
  and logged veto. The portfolio may not be executed, and the next one starts from the old holdings.
- `test_a_tripped_kill_switch_blocks_everything_until_a_person_resets_it`.

## Data and checks

- **Data:** the database `aegis_research` was not running. The returns were rebuilt from Stage 1's
  raw price files with the project's own code for Stages 1 to 3, in a separate PostgreSQL database.
  They have the `data_hash` of Stage 6's results, `2fd4aa194cb7`, and the regimes have the same
  configuration, `6296509d63a5`.
- **Same as Stage 6:** without the engine, every figure of both strategies equals Stage 6's.
- **Second calculation:** separate code that counts dollars from the raw prices gave the same 41
  vetoes, 4 exceptions and 6 trips, also with another solver, and the same 39 breach days.
- **Same as the commands:** on made-up prices, a test runs `portfolio_optimization`, `monitor`,
  `check` and `reset` date by date, and the replay takes the same decisions.
- **Repeatable:** a second run wrote identical files.

## Limits

- The limits were chosen after seeing Stage 6's results on the same years. The replays show what
  they do, not that they are good values.
- The VaR was tested on the holdings of one strategy. Riskier portfolios could give another result.
- A fixed rule resets the switch here. A person could act sooner or later.
- The other known limits of the protocol apply too, above all one schedule of dates and constant
  costs even in a crisis.
