# Stage 8 Evaluation Protocol

Fixed on 2026-12-31, before any order was simulated on real prices. The dates, sizes and numbers are
locked in [`evaluation/protocol.py`](../execution_engine/evaluation/protocol.py). Anything added
once results are known will be labelled as added afterwards.

## Questions

1. **Are the simulated trading costs plausible?** They should not be below published estimates, and
   not above the 0.05% per side that Stage 6 assumed. This is the one test.
2. **What do real orders change** compared with Stage 6's assumption that every portfolio is bought
   in full at the next close? This is description, not a test.
3. **What would emergency liquidation have done in real crises?** The kill switch, a liquidation and
   the recovery are replayed through 2008, March 2020 and 2022. This is description too.

The answers will be reported whatever they are.

## Data and dates

- **Same as Stages 6 and 7:** the 20 ETFs, the 166 decision dates from 2013-01-03 to 2026-10-14 and
  the 17 dates of the 2008 replay. The returns must have the `data_hash` of Stage 6's results, which
  starts with `2fd4aa194cb7`.
- **New:** open, close, volume and dividends of the same stored bars.
- **No look-ahead:** an order is planned with the close, volatility and average volume up to its
  decision. The bar of the next session is used only to fill it.
- **No date is dropped.** An order that cannot be filled stays open, as in the engine.

## Strategies

- **`ewma`** and **`equal_weight`** of Stage 6, with its locked numbers.
- **Not `regime`**, the default: it needs the regime history of a database that is not available
  for this run. Stage 6 found no clear difference between it and `ewma` (Sharpe ratio 0.649 and
  0.633).

## The simulation

- **The engine's own code** plans, fills and values: the schedules, the slippage model and the
  simulated broker, with the settings approved on 2026-12-31. Only the database is left out.
- **Prices within a session** move in a straight line from the open to the close, because there are
  no intraday data. **Volume** follows the assumed curve.
- **Dividends** are paid in cash on their date and stay in cash until the next rebalance.

| Setting | Value | Based on |
| --- | --- | --- |
| Starting cash | $1,000,000 | Approved |
| Half spread | 0.02% | Wider than usual for these ETFs |
| Temporary impact | 1.0 × daily volatility × √(share of the volume) | Rule of thumb: trading a day's volume costs about a day's volatility |
| Permanent impact | 0.314 × daily volatility × share of the volume | [Almgren, Thum, Hauptmann and Li (2005)][almgren-2005] |
| Largest share of the volume | 10%, and 20% in a liquidation | Approved |
| Cash that a rebalance leaves | 0.5% | Approved |

## The test

- **Measured:** the cost of all orders of `ewma` with $1,000,000, from the second rebalance on:
  spread and impact in dollars, divided by the dollars traded. The move of the market until the fill
  is reported separately, because it is luck and not cost.
- **Lower bound:** what the formula of Almgren et al. (2005) gives for the same orders:
  `0.142 × volatility × (share of the volume)^0.6 + 0.314 / 2 × volatility × share of the volume`,
  averaged in the same way (section 4.3 of the paper, for an order that takes one whole session).
  Their factor for shares outstanding is left out, because ETFs create and redeem shares. The
  formula has no spread, so it is a lower bound.
- **Upper bound:** 0.05%, Stage 6's `cost_per_side`.

| Average cost | Conclusion |
| --- | --- |
| Between the bounds | Plausible, and Stage 6's assumption was cautious enough at this size |
| Below the lower bound | The simulation is too optimistic |
| Above 0.05% | Stage 6's returns after costs were too high |

A failed test is reported as failed. The settings are not changed afterwards to pass it.

## Described, not tested

- **Size:** the same orders with $10 million and $100 million: cost, orders not finished on their
  first day, and the longest time to finish.
- **Schedules:** `vwap`, `twap` and `almgren_chriss`: cost, and how much the total slippage varies.
  The broker's volume follows the very curve that `vwap` uses, which favours `vwap`. Each is
  therefore also run with volume spread evenly over the day.
- **Abnormal days:** the ten orders with the largest share of the volume.
- **Against Stage 6:** return, volatility, worst drawdown and turnover of the simulated account,
  next to Stage 6's calculation for the same targets, and the largest gap between the two values.

## Replays

A rule stands in for the person, because nobody can say what a person would have done.

| Run | After a trip |
| --- | --- |
| `no switch` | Trading goes on. For comparison only |
| `hold` | Trading halts and positions are kept. This is what the engine does by itself |
| `liquidate` | As `hold`, and the person starts a liquidation at the same close |

- **Recovery:** at the first decision date at least 63 sessions after the trip at which the engine
  allows it: the drawdown is back at 15% or below, or the one-day VaR of the holdings is at most
  1.25%, and all other risk checks pass. That portfolio is then judged like any other. 63 sessions
  is Stage 7's rule for a reset.
- **Portfolios** are judged by Stage 7's limits. `ewma` and `equal_weight` use no regimes, so the
  two regime limits do not apply.
- **Strategies:** both from 2013 to 2026. In 2008 only `equal_weight`, for the reason given in the
  [Stage 7 protocol](stage_7_evaluation_protocol.md).
- **Reported:** every trip, liquidation and recovery with its date, drawdown and cost; days without
  trading; and return, volatility and worst drawdown for the whole time and each crisis.
- **Checked:** after every session our books must match the broker's, and the value of the account
  must follow from its fills, dividends and prices in a second calculation in separate code.

## Exit test

Stage 8 passes when automated tests on PostgreSQL show the whole chain:

1. Target weights become approved orders and simulated fills, with their slippage stored and logged,
   and cash and positions add up.
2. A trip cancels the open orders, keeps the positions and blocks the next portfolio, also when the
   portfolio was accepted before the trip or the order goes to the database directly.
3. An authorized sale that reduces risk is still possible, and one that could raise it is refused.
4. An emergency liquidation cancels, compares the books, sells and verifies. If the books differ, it
   sells nothing.
5. Trading resumes only after a confirmed recovery whose conditions are met.

The results of this evaluation are not part of the exit test.

## Known limits

- **Assumed, not measured:** the volume curve, the price path within a day, the spread and the
  impact. The test shows only that the costs are plausible, not that they are right.
- **The published formula** was estimated on large US stocks, not on ETFs.
- **These years are not untouched.** The limits, the 63 sessions and the crises were chosen knowing
  earlier results. The replays cannot show that a liquidation is a good rule, only what it did.
- **The recovery rule is partly tested on itself:** after a full sale the VaR is zero, so only the
  63 sessions keep the account in cash.
- **Prices are daily.** The switch reacts at the close, and a liquidation sells during the next
  session at the earliest.
- **Dividends** are paid on the ex-date, earlier than in reality. Taxes and interest on cash are
  left out.
- **Spreads** are constant here. In a real crash they widen, so a liquidation would cost more.

[almgren-2005]: https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf
