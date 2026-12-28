# Stage 7 Evaluation Protocol

Fixed on 2026-12-28, before any VaR, breach or vetoed portfolio was computed. The dates, limits and
numbers are locked in [`evaluation/protocol.py`](../risk_engine/evaluation/protocol.py). Anything
added once results are known will be labelled as added afterwards.

## Questions

1. **Is the deciding VaR right?** Losses should exceed it on 1% of days. This is the one test.
2. **What do the limits and the kill switch do in real crises?** They are replayed through 2008,
   March 2020 and 2022. This is description, not a test.

Both answers will be reported whatever they are.

## Data and dates

- **Same as Stage 6:** the data, the 166 decision dates from 2013-01-03 to 2026-10-14, trading at
  the next close, and the costs of the [Stage 6 protocol](stage_6_evaluation_protocol.md). The
  returns must have the `data_hash` of Stage 6's results, which starts with `2fd4aa194cb7`.
- **No look-ahead:** the VaR of a close uses the 1,260 daily returns up to that close.
- **For the test:** a VaR at every close from 2013-01-04, the first trade, to 2026-11-12. The 3,486
  losses that they are compared with run from 2013-01-07 to 2026-11-13.
- **No date is dropped.**

## The deciding VaR

For the weights held at a close, after any trade:

1. Take the return that these weights would have had on each of the last 1,260 sessions.
2. Follow their volatility with a moving average of squared returns. It starts as the plain average
   of the first 60 sessions. After that, the past keeps 94% of its weight each day and the newest
   return gets 6%, as in [RiskMetrics][riskmetrics] for daily returns.
3. Divide each of the other 1,200 returns by the volatility expected for its day, which uses earlier
   returns only. Multiply it by the volatility expected for the next session.
4. The VaR at 99% is the 12th largest of these 1,200 losses, and CVaR the average of the 12 largest.

This is the historical simulation with volatility updating of [Hull and White (1998)][hull-white],
applied to the portfolio as a whole. Its numbers were not tuned.

## The test

- **Losses:** those of the weights that `regime`, Stage 6's default strategy, held, before costs. No
  portfolio is vetoed here, so the limits cannot change what the VaR is tested on.
- **Breach:** a loss above the VaR of the close before.
- **Test:** [Kupiec's test (1995)][kupiec] at 5% significance. 34.9 breaches are expected in 3,486
  days.

| Breaches | Conclusion |
| --- | --- |
| 24 to 46 | Consistent with 1% |
| Fewer than 24 | The VaR overstates risk |
| More than 46 | The VaR understates risk |

If the true rate is 1%, the test wrongly rejects it 4.9% of the time. It notices other rates this
often:

| True rate | 0.5% | 0.7% | 1.3% | 1.5% | 2% |
| --- | --- | --- | --- | --- | --- |
| Rejected | 92% | 44% | 42% | 79% | 99.8% |

A failed test is reported as failed, and the VaR is not changed afterwards to pass it.

## Described, not tested

- **Other methods** for the same day: plain historical VaR, parametric VaR with the optimizer's
  covariance, and Monte Carlo VaR from 10,000 of Stage 5's scenarios.
- **The 95% level** for all four methods, where 174.3 breaches are expected.
- **Periods:** breaches in the calm year, the COVID crash and the rate hikes of Stage 6.
- **Clusters:** the most breaches in any 21 consecutive sessions. Kupiec's test counts breaches and
  cannot see clusters. Independent breaches would give 2 or 3 in 96% of cases.
- **CVaR:** the average loss on days with a breach, next to the average CVaR of those days.

## Limits

These values were approved on 2026-12-28. They were chosen knowing Stage 6's results, so the replays
cannot show that they are good values, only what they do.

| Limit | Value | Based on |
| --- | --- | --- |
| One-day VaR at 99% | 2.5% | About 17% volatility a year, roughly SPY at normal risk; `regime` had 8.7% |
| One ETF | 25% | Stage 6's limit, checked separately |
| Equity ETFs together (12, with VNQ) | 75% | Equal weight holds 60% |
| Commodity ETFs together (3) | 30% | Equal weight holds 15% |
| Drawdown, warning only | 10% | Early notice, two thirds of the way to the kill switch |
| Drawdown that trips the kill switch | 15% | About 1.7 times the yearly volatility of `regime` |
| Age of an unusable regime signal | 5 sessions | Up to 5 only warns; older or no history is a veto |
| Missed refits of the regime model | 1 | One (model age 64 to 126 sessions) only warns; two are a veto |

- A portfolio above the VaR limit is still accepted if its VaR and its CVaR are both below those of
  the current holdings.
- Bond ETFs have no limit as a group.
- If regimes are unusable for another reason, that only warns, because the deciding VaR does not
  need them.

## Replays

- **Strategies:** Stage 6's `regime` and `equal_weight`, each with and without the risk engine, over
  the 166 decisions. `regime` is solved again from the holdings that it really has.
- **With the engine:** each portfolio is judged by the limits above and the rules in
  [`contracts.py`](../risk_engine/contracts.py). Equal weight uses no regimes, so the two regime
  limits do not apply to it. After a veto nothing is traded, and the holdings move with prices.
- **Reset:** in reality a person resets the kill switch. Here it is reset at the first decision at
  least 63 sessions after the trip. That portfolio is then judged like any other.
- **Reported:** every trip with its date and drawdown, and every veto with the rules that caused it.
  For the whole time and each crisis: return, volatility, worst drawdown and turnover, with and
  without the engine.
- **Checked:** a second calculation in separate code must give the same trips and vetoes.

| Crisis | Sessions | Known beforehand from Stage 6 |
| --- | --- | --- |
| 2008 | 2008-01-03 to 2009-06-30 | Nothing |
| COVID crash | 2020-02-19 to 2020-04-30 | `regime` fell 19.5% and equal weight 27.8%, so both switches should trip |
| Rate hikes | 2022-01-03 to 2022-12-30 | Equal weight fell 17.0%, so its switch should trip; `regime` fell 14.0% and may only warn |

**2008 is a smaller test.** Stage 6's portfolios, regimes and five years of earlier returns do not
exist there. Only equal weight and the drawdown limits are replayed, in a run of its own with 17
decisions, every 21 sessions from 2008-01-03 to 2009-05-05. The period ends with the recession.

## Exit test

Stage 7 passes when an automated test on PostgreSQL shows the whole chain:

1. A portfolio that Stage 6 allows is vetoed because one weight is above the engine's own limit.
2. The veto is stored and logged with the limit, the measured value and the reason.
3. The portfolio may not be executed, and the next one starts from the old holdings.

A second test trips the kill switch, shows that it blocks an otherwise acceptable portfolio, and
resets it. The results of this evaluation are not part of the exit test.

## Known limits

- These years are not untouched: the limits were chosen after seeing Stage 6's results on them.
- Kupiec's test assumes independent breaches. If they come in clusters, it rejects a correct average
  rate more often than 4.9% of the time.
- Stage 6 and Stage 7 share the same prices, so wrong prices would mislead both.
- A tripped switch blocks trades but sells nothing, because orders belong to Stage 8. The replays
  show the effect of blocking alone.
- The reset rule is an assumption. A person could act sooner or later.
- Stage 6's limits apply too: one schedule of dates, constant costs and only ETFs that still exist.

[hull-white]: https://www.risk.net/journal-of-risk/2161156/incorporating-volatility-updating-into-the-historical-simulation-method-for-value-at-risk
[kupiec]: https://econpapers.repec.org/RePEc:fip:fedgfe:95-24
[riskmetrics]: https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a
