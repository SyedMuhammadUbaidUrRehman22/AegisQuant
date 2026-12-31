# Stage 8 Evaluation Results

Measured on 2026-12-31 with the code of `python -m execution_engine.evaluation`, by the rules of the
[protocol](stage_8_evaluation_protocol.md), which were fixed before any order was simulated on real
prices. No setting was changed after the results were known.

## Are the simulated trading costs plausible?

**Yes, for an account of $1,000,000.** All orders of `ewma` after its first purchase:

| Orders | Dollars traded | Lower bound | Cost | Upper bound |
| --- | --- | --- | --- | --- |
| 2,587 | $26.1 million | 0.0007% | **0.0336%** | 0.0500% |

The test has two weaknesses:

- **Most of the cost is an assumption.** The assumed half spread alone is 0.0200%. The impact is the
  other 0.0136%, about 20 times what the published formula gives for the same orders. If the
  simulation is wrong, it is more likely too expensive than too cheap.
- **Luck is much larger than cost.** Until the fills, prices moved by 0.19% in favour of the orders
  on average, and from order to order this varied by 0.95%.

## Described, not tested

**Size.** Stage 6's 0.05% is too low for an account of $10 million or more. Every order was filled
in the end.

| Starting cash | Dollars traded | Cost | Published formula | Orders not done on the first day | Longest |
| --- | --- | --- | --- | --- | --- |
| $1,000,000 | $26 million | 0.034% | 0.001% | 0 of 2,587 | 1 session |
| $10,000,000 | $261 million | 0.063% | 0.003% | 0 of 2,596 | 1 session |
| $100,000,000 | $2,584 million | 0.157% | 0.013% | 3 of 2,597 | 2 sessions |

**Schedules.** At this size they make no real difference. Each is cheapest if the volume behaves as
it assumes. With the approved risk aversion, `almgren_chriss` trades almost like `twap`.

| Volume within the day | `vwap` | `twap` | `almgren_chriss` |
| --- | --- | --- | --- |
| assumed curve | 0.0336% | 0.0344% | 0.0345% |
| even volume | 0.0347% | 0.0336% | 0.0337% |

**Abnormal days.** The order with the largest share of the volume took 0.14% of a session, far below
the limit of 10%. So abnormal volume was never a problem at this size, and this evaluation does not
show what would happen if it were.

**Against Stage 6.** Its assumption that every portfolio is bought in full at the next close was
good enough. Each cell shows Stage 6's calculation and then the simulated account, for the same
targets. All values are per year, except the drawdown and the gap between the two values.

| Strategy | Return | Volatility | Worst drawdown | Turnover | Cost | Largest gap |
| --- | --- | --- | --- | --- | --- | --- |
| `ewma` | 7.25% → 7.24% | 9.73% → 9.68% | -21.14% → -21.09% | 61% → 58% | 0.061% → 0.039% | 0.43% on 2016-02-11 |
| `equal_weight` | 8.64% → 8.59% | 11.28% → 11.25% | -27.78% → -27.87% | 18% → 18% | 0.018% → 0.009% | 0.78% on 2026-08-04 |

## What would an emergency liquidation have done?

**It made the worst drawdown smaller, and the return lower in every crisis.** It sold after the fall
and was not invested when prices recovered. Each cell shows `no switch` / `hold` / `liquidate`.

| Strategy | Period | Return | Volatility | Worst drawdown |
| --- | --- | --- | --- | --- |
| `ewma` | whole time, per year | 6.9% / 7.1% / 5.9% | 9.5% / 9.6% / 9.2% | -21.4% / -21.4% / -19.9% |
| `ewma` | COVID crash | -12.6% / -11.6% / -14.8% | 27.2% / 27.5% / 21.3% | -21.4% / -21.4% / -16.6% |
| `ewma` | 2022 | -9.2% / -8.9% / -15.1% | 14.3% / 14.5% / 11.8% | -17.8% / -17.8% / -16.1% |
| `equal_weight` | whole time, per year | 8.5% / 8.4% / 6.4% | 11.0% / 11.0% / 9.6% | -26.5% / -26.5% / -20.2% |
| `equal_weight` | COVID crash | -14.0% / -14.0% / -16.4% | 42.4% / 42.4% / 27.2% | -26.5% / -26.5% / -20.1% |
| `equal_weight` | 2022 | -9.0% / -9.0% / -15.4% | 15.4% / 15.4% / 12.2% | -17.2% / -17.3% / -16.4% |
| `equal_weight` in 2008 | 2008-01-07 to 2009-06-05, per year | -12.8% / -13.7% / -17.3% | 27.7% / 24.6% / 12.9% | -40.5% / -37.4% / -27.8% |

Every liquidation was finished in the next session. A positive amount in the column for the market
means that prices rose until the sale:

| Strategy | Trip | Drawdown | Sold | Cost | Market until sold | Trades again: `hold` | Trades again: `liquidate` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ewma` | 2020-03-12 | 16.6% | $1,296,549 | $417, 0.032% | $24,487 | 2020-07-08 | 2020-07-08 |
| `ewma` | 2022-09-23 | 15.3% | $1,406,972 | $515, 0.037% | -$12,871 | 2026-05-14 | 2023-01-06 |
| `equal_weight` | 2020-03-12 | 20.1% | $1,346,821 | $491, 0.036% | $54,962 | 2021-01-06 | 2020-07-08 |
| `equal_weight` | 2022-09-23 | 15.6% | $1,438,291 | $437, 0.030% | -$14,292 | 2023-02-07 | 2023-01-06 |
| `equal_weight` in 2008 | 2008-09-17 | 15.6% | $901,978 | $344, 0.038% | $19,240 | not before the end | 2009-01-02 |
| `equal_weight` in 2008 | 2009-02-27 | 15.3% | $753,812 | $300, 0.040% | -$18,801 | no trip in `hold` | not before the end |

Sessions that began without permission to trade a portfolio:

| Strategy | `hold` | `liquidate` |
| --- | --- | --- |
| `ewma` | 993 of 3,486 | 153 of 3,486 |
| `equal_weight` | 300 of 3,486 | 153 of 3,486 |
| `equal_weight` in 2008 | 180 of 357 | 142 of 357 |

- **No liquidation keeps a loss at 15%.** The switch reacts at the close, and the sale follows
  during the next session. `equal_weight` was already 20.1% down when the switch tripped in 2020.
- **Buying back can fail too.** In 2008 the account bought again on the first date allowed, tripped
  a second time, and sold one week before the lowest prices of the crisis.
- **A real liquidation would cost more**, because spreads widen in a crash. Here they are constant.

**Added afterwards**, to explain these results:

- **`hold` stopped `ewma` for three and a half years, from 2022-09-23 to 2026-05-14.** Its drawdown
  was back below 15% on the first possible date. What blocked the recovery on all 40 dates was one
  ETF: `DIA` had drifted to between 25.05% and 27.75% of the account, and its limit is 25%. On three
  of them the VaR was too high as well. A recovery needs all risk checks to pass, and while trading
  is halted nothing is rebalanced. A person would sell a little of it with `python -m
  execution_engine reduce` and then recover. The rule of this replay does not do that.
- **`equal_weight` was stopped until 2021-01-06** by the VaR of its holdings, which stayed between
  2.60% and 3.77%. The limit is 2.50%.

## Checks

- After every session of every run, our books matched the broker's. A second calculation of the
  account's value in separate code differed by at most 1.9e-10 of it.
- `data_hash` is `2fd4aa194cb7`, as the protocol demands. The prices were read from the stored raw
  files, because the database `aegis_research` was not running.
- After the first run, the formula for the drawdown at a recovery was replaced by the engine's own,
  which also counts a peak after the trip. In the second run every result stayed the same; only the
  drawdown at some recoveries differs, after the 15th decimal.
