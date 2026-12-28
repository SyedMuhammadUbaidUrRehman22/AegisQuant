# Stage 6 Evaluation Protocol

Fixed on 2026-12-26, before any portfolio return was computed. The dates and numbers are locked in
[`evaluation/protocol.py`](../portfolio_optimization/evaluation/protocol.py). Anything added once
results are known will be labelled as added afterwards.

**Changed on 2026-12-28, still before any portfolio return was computed:** `regime` and `ewma` no
longer assume less risk than normal, see "at least normal" under Strategies. Before, they typically
took 1.4 to 1.5 times the risk of equal weight in calm markets, judged by weights and estimated risk
alone. Dates and numbers are unchanged.

## Question

Does using Stage 3's regimes in the risk estimate give a better portfolio than an exponentially
weighted moving average (EWMA), a simple estimate that also reacts to recent volatility? Stage 5
found no clear advantage for regimes in forecasting risk, so "no clear difference" is the likeliest
answer. It will be reported whatever it is.

## Data and dates

- **Data:** adjusted closes of the 20 ETFs in `monte_carlo.instruments`, from `aegis_research` as of
  `2026-12-04T21:00:00Z`.
- **No look-ahead:** a decision uses the 1,260 daily returns up to its own date, and regime
  probabilities from models trained before it.
- **Decision dates:** the first session with 1,260 daily returns behind it, **2013-01-03**, then
  every 21 sessions while the whole holding period ends by 2026-12-04. That gives **166 dates**; the
  second is 2013-02-04 and the last 2026-10-14.
- **Reproducible:** the dates follow from the `XNYS` calendar alone, counted from 2008-01-02. The
  SHA-256 of the list is `fcd295d53381d40a1d2bc1a58cac7e5a73529d8f51b82849abb52efbc1c92d53`.
- **Timing:** a decision at the close of session `d` is traded at the close of `d + 1` and held to
  the close of `d + 22`. The 3,486 daily returns run from 2013-01-07 to 2026-11-13.
- **No date is dropped.** Where regimes are unusable, the regime strategies use the regime-free
  estimate, and the results say how many dates that was.

## Strategies

All are long-only and fully invested, with at most 25% per ETF, and trade on the same dates at the
same cost. The first five are solved by the optimizer with risk aversion 5.

| Strategy | Expected returns | Risk estimate | Role |
| --- | --- | --- | --- |
| `regime` | implied by equal weight | regime covariance, at least normal | default settings |
| `ewma` | implied by equal weight | EWMA covariance, at least normal | main comparison |
| `regime_risk_aversion` | implied by equal weight | regime-free covariance | described only |
| `minimum_variance` | zero | regime-free covariance | described only |
| `historical_returns` | historical means | regime-free covariance | described only |
| `equal_weight` | - | - | described only |
| `inverse_volatility` | - | regime-free volatilities | described only |

- **Implied by equal weight:** the returns that make 5% in each ETF the best portfolio under the
  regime-free covariance and risk aversion 5.
- **Regime covariance:** Stage 5's, over the coming 21 sessions.
- **At least normal:** where equal weight is less volatile under the strategy's own covariance than
  under the regime-free one, the regime-free one is used. The strategies can then cut risk in
  stressed markets, but calm markets do not make them add any. Both follow the same rule, so their
  difference still shows what regimes add. The results say how many dates used the regime-free one.
- **EWMA:** Stage 5's estimator for one regime, with weight `0.97^age` on each session in place of a
  regime probability. RiskMetrics uses 0.97 for one-month forecasts from daily returns (section 5.3
  of its [1996 document][riskmetrics]).
- **Regime risk aversion:** `5 * (1 + p)`, where `p` is the probability of the most volatile regime
  on the decision date.
- **Inverse volatility:** weights proportional to 1 / volatility. Weights above 25% are capped and
  the excess is shared among the other ETFs in proportion, until every weight fits.

## Returns and costs

- Weights drift with prices between trades.
- The optimizer sees the holdings at the decision's close. The cost is charged on the holdings at
  the trade's close, and deducted there.
- A trade costs 0.10% of one-way turnover: 0.05% to sell and 0.05% to buy. The first purchase is
  free for every strategy.

## Main measure

The annualized Sharpe ratio after costs: the mean daily return above SHY, divided by the standard
deviation of that difference, times the square root of 252. SHY (1-3 year Treasuries) stands in for
cash, because the data has no cash rate.

The one test is **`regime` minus `ewma`**, with a 95% percentile interval from a circular block
bootstrap: 10,000 resamples of 21-session blocks, seed 0, the same blocks for both strategies.

| Interval | Conclusion |
| --- | --- |
| Above zero | Regimes helped |
| Below zero | Regimes hurt |
| Contains zero | No clear difference |

On simulated returns with no true difference, this rule wrongly picked a winner 5-6% of the time.
The interval is about ±0.17 if the two return series correlate at 0.95 and ±0.07 at 0.99, so smaller
differences cannot be detected. For a large true difference it is somewhat too narrow: it covered
the truth 87-95% of the time.

Everything else is description, not a test: return, volatility, Sharpe ratio, worst drawdown,
turnover and cost of every strategy, and the same figures within the periods below. No default
setting changes automatically because of a result.

## Exit test

Stage 6 passes when all five optimized strategies, on all 166 dates and on every session below, have
solver status `optimal` and weights that sum to one and respect the limits within 0.000001.
Performance is not part of it.

| Period | First session | Last session | Sessions |
| --- | --- | --- | --- |
| Calm | 2017-01-03 | 2017-12-29 | 251 |
| COVID crash | 2020-02-19 | 2020-04-30 | 51 |
| Rate hikes | 2022-01-03 | 2022-12-30 | 251 |

Each of these sessions is solved as if it were a decision date, from the holdings on that day. These
extra solves do not change the holdings.

## Known limits

- These years are not untouched. Stage 5 compared regimes with EWMA on them and chose the
  1,260-session lookback afterwards.
- The default settings were chosen after looking at weights, turnover and estimated risk, but never
  at returns.
- On 102 of the 166 dates, `regime` and `ewma` both use the regime-free covariance. Their difference
  rests mainly on the other 64.
- The ETF list is fixed and holds only funds that still exist. Prices are one adjusted snapshot.
- The cost is constant, so it is probably too low in a crisis, and market impact is ignored.

[riskmetrics]: https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a
