# Stage 6 Evaluation Results

Measured on 2026-12-28 with `python -m portfolio_optimization.evaluation`, by the rules of the
[protocol](stage_6_evaluation_protocol.md), which were fixed before any portfolio return was
computed. 166 decisions from 2013-01-03 to 2026-10-14 give 3,486 daily returns, from 2013-01-07 to
2026-11-13. Everything is after costs.

## Do regimes help?

**No clear difference.**

| | `regime` | `ewma` | Difference | 95% interval |
| --- | --- | --- | --- | --- |
| Sharpe ratio | 0.649 | 0.633 | +0.016 | -0.155 to +0.188 |

The interval contains zero, so there is no evidence that regimes help or hurt. It does not show that
they make no difference either: a true difference of up to about 0.17 could go unnoticed, as the
protocol expected. The daily returns of the two strategies have a correlation of 0.94.

Stage 5 found the same for forecasting risk: regimes had no clear advantage over an EWMA. No default
setting changes because of this result.

## All strategies

| Strategy | Return per year | Volatility | Sharpe ratio | Worst drawdown | Turnover per year | Cost per year |
| --- | --- | --- | --- | --- | --- | --- |
| `regime` | 6.8% | 8.7% | 0.65 | -19.5% | 42% | 0.042% |
| `ewma` | 7.3% | 9.7% | 0.63 | -21.0% | 56% | 0.056% |
| `regime_risk_aversion` | 7.2% | 8.9% | 0.68 | -20.5% | 33% | 0.033% |
| `minimum_variance` | 3.7% | 4.9% | 0.56 | -14.8% | 5% | 0.005% |
| `historical_returns` | 11.1% | 14.5% | 0.70 | -30.5% | 71% | 0.071% |
| `equal_weight` | 8.6% | 11.3% | 0.67 | -27.8% | 18% | 0.018% |
| `inverse_volatility` | 6.1% | 7.1% | 0.70 | -17.0% | 14% | 0.014% |

This is description, not a test:

- **Against equal weight,** the default strategy `regime` took less risk and earned less. Its Sharpe
  ratio is about the same, so the optimizer made the portfolio calmer, but no better for the risk
  taken.
- **Among all strategies,** the Sharpe ratios lie between 0.56 and 0.70. As a rule of thumb, the
  Sharpe ratio of one strategy over 14 years is uncertain by about ±0.5. The order therefore says
  little about which strategy is better.
- **Costs** took at most 0.07% a year.

## The three periods

Returns, turnover and costs are totals for the period, not per year.

**Calm market, 2017** (251 sessions)

| Strategy | Return | Volatility | Sharpe ratio | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `regime` | 12.1% | 4.3% | 2.64 | -2.0% | 3% | 0.003% |
| `ewma` | 13.9% | 5.0% | 2.55 | -2.7% | 3% | 0.003% |
| `regime_risk_aversion` | 13.2% | 4.3% | 2.89 | -2.0% | 2% | 0.002% |
| `minimum_variance` | 5.7% | 2.8% | 2.22 | -1.8% | 3% | 0.003% |
| `historical_returns` | 23.2% | 7.1% | 2.85 | -2.4% | 57% | 0.057% |
| `equal_weight` | 14.5% | 4.7% | 2.89 | -2.5% | 12% | 0.012% |
| `inverse_volatility` | 10.2% | 3.1% | 3.27 | -1.6% | 9% | 0.009% |

**COVID crash, 2020-02-19 to 2020-04-30** (51 sessions)

| Strategy | Return | Volatility | Sharpe ratio | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `regime` | -11.6% | 26.5% | -2.53 | -19.5% | 24% | 0.024% |
| `ewma` | -12.2% | 26.8% | -2.61 | -21.0% | 80% | 0.080% |
| `regime_risk_aversion` | -11.5% | 30.4% | -2.16 | -20.5% | 13% | 0.013% |
| `minimum_variance` | 0.0% | 14.5% | -0.76 | -9.0% | 3% | 0.003% |
| `historical_returns` | -8.8% | 48.8% | -0.92 | -24.8% | 39% | 0.039% |
| `equal_weight` | -15.4% | 45.5% | -1.82 | -27.8% | 7% | 0.007% |
| `inverse_volatility` | -6.9% | 27.3% | -1.57 | -17.0% | 7% | 0.007% |

**Rate hikes, 2022** (251 sessions)

| Strategy | Return | Volatility | Sharpe ratio | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `regime` | -8.1% | 10.2% | -0.44 | -14.0% | 37% | 0.037% |
| `ewma` | -9.2% | 14.8% | -0.33 | -18.0% | 135% | 0.135% |
| `regime_risk_aversion` | -7.8% | 10.2% | -0.40 | -13.4% | 31% | 0.031% |
| `minimum_variance` | -10.5% | 8.2% | -1.07 | -14.8% | 8% | 0.008% |
| `historical_returns` | -25.3% | 19.2% | -1.28 | -29.9% | 82% | 0.082% |
| `equal_weight` | -8.5% | 15.7% | -0.25 | -17.0% | 24% | 0.024% |
| `inverse_volatility` | -9.7% | 10.7% | -0.60 | -15.2% | 19% | 0.019% |

In the crash, `regime` and `ewma` lost less than equal weight, but more than inverse volatility. In
those weeks `ewma` replaced 80% of its portfolio and `regime` 24%.

## Which risk estimate was used

Regimes were usable on all 166 dates. Where a strategy saw no more risk than normal, it used the
regime-free covariance: `regime` on 115 dates, `ewma` on 124, and both on 102.

## Exit test

**Passed.** The five optimized strategies were solved on all 166 dates and on the other 527 sessions
of the three periods. All 3,465 solves had status `optimal`, and the separate check confirmed them.
The weights sum to one within 0.00000000002 and lie between 0% and 25%.

## Data and checks

- **Data:** the database `aegis_research` was not running. The returns were rebuilt from Stage 1's
  raw price files and loaded into an SQLite copy of the tables, where Stage 3 was run again. They
  give Stage 4's dataset hash and both of Stage 5's run keys, so they are the data that the protocol
  names. A run on `aegis_research` should report the same `data_hash`, `2fd4aa194cb7`.
- **Second calculation:** separate code that counts dollars instead of weights gave the same figures
  within 0.0001 with another solver, and within 0.00000000001 with the same one.
- **Same as the command:** `regime` holds the portfolios that `python -m portfolio_optimization`
  stores when it is run date by date.
- **Repeatable:** a second run wrote identical files.

## Limits

- Only one schedule of dates was run. Another starting day would give somewhat different figures.
- The protocol's known limits apply. Above all, these years are not untouched, all ETFs in the list
  still exist, and costs are constant even in a crisis.
- Past Sharpe ratios are weak evidence about future ones.
