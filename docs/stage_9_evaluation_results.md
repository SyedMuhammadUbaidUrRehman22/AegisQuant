# Stage 9 Evaluation Results

Measured on 2027-01-01 by the rules of the [protocol](stage_9_evaluation_protocol.md), which were
fixed before any walk-forward run on real prices. Every number on real prices comes from one run of
the commit `4222d3ff4183350ad2f14ab8a9ed16a5a735518a`. No setting was changed after the results were
known.

## Does the system run through the full history, without using the future?

**Yes, Stage 9 passes its exit test.**

| Condition | Result |
| --- | --- |
| One command works through all 166 dates, and the books always match the broker's | Passed: 1,494 records, nine for every date, settled up to 2026-11-13 |
| The blind run agrees with the main run | Passed: all 1,495 records are the same, one of them for the sessions after the last date |
| The run with the changed future agrees up to 2020-03-09 | Passed: all 783 records are the same |
| The four planted leaks are found | Passed, each at its own step |
| The shuffle test works on made-up markets | Passed: found in 17 of 20 markets with their own signal (at least 12 needed), and in 1 of 20 with that of another market (at most 4 allowed) |

What did not go as usual in the main run:

- **Forecasts:** no model could be approved on the first 40 dates, so normal risk was used. On the
  other 126 dates one was approved. Both numbers were expected.
- **Orders:** the engine blocked them on 13 dates: on 6 because trading was halted, on 2 because it
  had just been resumed, and on 5 because the one-day VaR of the new portfolio was above 2.50%.

## Does it matter on which days the regime signal shows high risk?

**No sign that it does.** With the signal of other days, the strategy had at least the same Sharpe
ratio in 492 of 1,000 runs. The p-value is 0.493, far above 0.05.

| After costs, per year | Real signal | Median with other days | At least as good |
| --- | --- | --- | --- |
| **Sharpe ratio**, which decides | 0.649 | 0.649 | 492 of 1,000 |
| Volatility | 8.67% | 9.83% | 0 of 1,000 |
| Error of the risk estimate | 0.3086 | 0.3829 | 0 of 1,000 |

- **The signal is used, and it says something about risk.** With other days, the strategy was more
  volatile and its risk estimate worse in every one of the 1,000 runs. These two counts are not
  p-values, see the protocol.
- **It did not pay off.** With its real signal, the strategy took less risk and earned less, in
  about the same proportion. Its Sharpe ratio is in the middle of those with the wrong days, which
  lie between 0.58 and 0.73 in 90% of the runs.
- **This is not proof that regimes are useless.** The protocol says beforehand that a moderate
  effect is often missed. It agrees with Stage 6, which found no clear difference between `regime`
  and `ewma`.

## How did the system do?

This is description, not a test. 3,486 daily returns from 2013-01-07 to 2026-11-13, after costs, per
year:

| Strategy | Return | Volatility | Sharpe ratio | 95% range | Better than luck | Sortino ratio | 95% range | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `regime` | 6.81% | 8.69% | 0.65 | 0.12 to 1.22 | 82% | 0.88 | 0.16 to 1.72 | -19.52% | 37% | 0.020% |
| `forecast` | 7.83% | 9.57% | 0.69 | 0.18 to 1.24 | 86% | 0.95 | 0.24 to 1.76 | -18.58% | 76% | 0.052% |
| `ewma` | 7.55% | 9.70% | 0.66 | 0.13 to 1.23 | 83% | 0.89 | 0.17 to 1.74 | -21.36% | 40% | 0.026% |
| `regime_risk_aversion` | 7.02% | 8.88% | 0.66 | 0.14 to 1.22 | 83% | 0.89 | 0.18 to 1.73 | -20.34% | 32% | 0.018% |
| `minimum_variance` | 3.58% | 4.80% | 0.54 | -0.00 to 1.11 | 71% | 0.75 | -0.00 to 1.60 | -14.82% | 6% | 0.003% |
| `historical_returns` | 10.51% | 12.88% | 0.74 | 0.25 to 1.27 | 90% | 1.02 | 0.33 to 1.82 | -29.41% | 33% | 0.021% |
| `equal_weight` | 8.35% | 10.95% | 0.66 | 0.14 to 1.24 | 84% | 0.90 | 0.18 to 1.79 | -26.50% | 14% | 0.007% |
| `inverse_volatility` | 6.04% | 6.95% | 0.70 | 0.16 to 1.29 | 87% | 0.96 | 0.21 to 1.88 | -16.17% | 12% | 0.005% |

- **No strategy is clearly better than luck.** "Better than luck" is the confidence that the true
  Sharpe ratio is above 0.39, which the best of eight strategies without any skill would reach. The
  best, `historical_returns`, has 90%. The usual demand is 95%.
- **The order says little.** The ranges overlap almost completely.
- **`regime` was calmer than `equal_weight`, not better.** It had less volatility and a smaller
  worst drawdown, but also a lower return. The Sharpe ratios are 0.65 and 0.66.
- **`forecast` is not clearly better than `ewma`.** Its Sharpe ratio is 0.69 instead of 0.66, with
  almost twice the turnover.
- **The chained system did what Stage 6 calculated.** There, `regime` had a return of 6.8%, a
  volatility of 8.7% and a Sharpe ratio of 0.65, without orders, limits or halts.

**COVID crash**, 2020-02-19 to 2020-04-30. Return and drawdown are those of the period:

| Strategy | Return | Volatility | Sharpe ratio | Sortino ratio | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `regime` | -11.87% | 26.89% | -2.54 | -3.00 | -19.52% | 72% | 0.043% |
| `forecast` | -10.65% | 23.51% | -2.65 | -3.11 | -18.49% | 314% | 0.204% |
| `ewma` | -11.65% | 27.47% | -2.44 | -2.84 | -21.36% | 193% | 0.130% |
| `regime_risk_aversion` | -11.34% | 30.36% | -2.13 | -2.61 | -20.34% | 45% | 0.024% |
| `minimum_variance` | -0.28% | 14.59% | -0.84 | -1.11 | -8.76% | 12% | 0.005% |
| `historical_returns` | -5.63% | 42.29% | -0.74 | -1.03 | -20.18% | 0% | 0.000% |
| `equal_weight` | -14.05% | 42.44% | -1.80 | -2.23 | -26.50% | 0% | 0.000% |
| `inverse_volatility` | -6.33% | 25.19% | -1.60 | -2.00 | -16.17% | 0% | 0.000% |

**2022**, 2022-01-03 to 2022-12-30:

| Strategy | Return | Volatility | Sharpe ratio | Sortino ratio | Worst drawdown | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `regime` | -8.23% | 10.26% | -0.46 | -0.65 | -14.07% | 36% | 0.021% |
| `forecast` | -7.37% | 14.14% | -0.20 | -0.28 | -16.02% | 182% | 0.148% |
| `ewma` | -9.13% | 14.58% | -0.33 | -0.46 | -18.08% | 91% | 0.068% |
| `regime_risk_aversion` | -8.02% | 10.18% | -0.44 | -0.61 | -13.20% | 31% | 0.017% |
| `minimum_variance` | -10.68% | 8.18% | -1.10 | -1.49 | -14.82% | 9% | 0.004% |
| `historical_returns` | -24.44% | 18.82% | -1.25 | -1.70 | -28.78% | 31% | 0.016% |
| `equal_weight` | -9.04% | 15.36% | -0.30 | -0.43 | -17.26% | 10% | 0.005% |
| `inverse_volatility` | -9.81% | 10.57% | -0.63 | -0.88 | -15.09% | 14% | 0.006% |

These periods are too short for a range.

## Exposure

Average of all closes:

| Strategy | Equity | Bond | Commodity | Cash | One-day VaR at 99% | Highest VaR |
| --- | --- | --- | --- | --- | --- | --- |
| `regime` | 49.1% | 36.3% | 13.9% | 0.7% | 1.48% | 5.25% |
| `forecast` | 56.1% | 28.9% | 14.2% | 0.8% | 1.60% | 5.40% |
| `ewma` | 55.6% | 28.9% | 14.8% | 0.7% | 1.62% | 6.04% |
| `regime_risk_aversion` | 51.1% | 35.9% | 12.3% | 0.7% | 1.52% | 7.18% |
| `minimum_variance` | 15.3% | 78.3% | 5.9% | 0.6% | 0.77% | 3.31% |
| `historical_returns` | 65.5% | 18.4% | 11.3% | 4.7% | 2.09% | 10.22% |
| `equal_weight` | 59.4% | 24.9% | 14.9% | 0.8% | 1.85% | 11.74% |
| `inverse_volatility` | 37.6% | 54.0% | 7.7% | 0.7% | 1.14% | 5.39% |

`regime` by year:

| Year | Equity | Bond | Commodity | Cash | One-day VaR at 99% |
| --- | --- | --- | --- | --- | --- |
| 2013 | 61.0% | 23.9% | 14.5% | 0.6% | 1.43% |
| 2014 | 60.6% | 24.2% | 14.6% | 0.6% | 1.10% |
| 2015 | 52.9% | 32.9% | 13.6% | 0.6% | 1.46% |
| 2016 | 50.9% | 35.8% | 12.7% | 0.7% | 1.45% |
| 2017 | 54.6% | 31.4% | 13.3% | 0.6% | 0.82% |
| 2018 | 39.2% | 46.9% | 13.2% | 0.6% | 0.99% |
| 2019 | 43.6% | 41.8% | 13.9% | 0.7% | 1.14% |
| 2020 | 34.8% | 51.0% | 12.9% | 1.3% | 2.07% |
| 2021 | 51.7% | 34.1% | 13.6% | 0.6% | 1.72% |
| 2022 | 32.3% | 54.3% | 12.7% | 0.7% | 2.07% |
| 2023 | 52.6% | 33.0% | 13.7% | 0.7% | 1.76% |
| 2024 | 54.4% | 30.2% | 14.8% | 0.7% | 1.58% |
| 2025 | 48.8% | 34.8% | 15.7% | 0.7% | 1.50% |
| 2026 | 50.5% | 33.4% | 15.3% | 0.8% | 1.70% |

It held the most bonds in 2022 (54%), when bonds fell together with stocks.

## Kill switch

| Strategy | Sessions halted, of 3,486 | What happened |
| --- | --- | --- |
| `regime` | 157 | 2016-01-15 tripped at a drawdown of 15.1%<br>2016-05-05 recovered at a drawdown of 7.5%<br>2020-03-12 tripped at a drawdown of 15.5%<br>2020-07-08 recovered at a drawdown of 7.6% |
| `forecast` | 170 | 2020-03-17 tripped at a drawdown of 15.3%<br>2020-07-08 recovered at a drawdown of 7.8%<br>2022-09-26 tripped at a drawdown of 15.5%<br>2023-01-06 sold 155 shares of DIA, which was above its limit<br>2023-02-07 recovered at a drawdown of 5.6% |
| `ewma` | 174 | 2020-03-12 tripped at a drawdown of 16.6%<br>2020-07-08 recovered at a drawdown of 5.8%<br>2022-09-23 tripped at a drawdown of 15.8%<br>2023-01-06 sold 149 shares of DIA, which was above its limit<br>2023-02-07 recovered at a drawdown of 7.7% |
| `regime_risk_aversion` | 81 | 2020-03-12 tripped at a drawdown of 15.9%<br>2020-07-08 recovered at a drawdown of 7.0% |
| `minimum_variance` | 0 | nothing |
| `historical_returns` | 406 | 2020-03-12 tripped at a drawdown of 16.5%<br>2020-07-08 sold 1,197 shares of QQQ, which was above its limit<br>2020-08-06 recovered at a drawdown of 0.0%<br>2022-04-22 tripped at a drawdown of 15.5%<br>2022-08-08 sold 778 shares of XLK, which was above its limit<br>2022-09-07 sold 324 shares of GLD, which was above its limit<br>2023-01-06 sold 296 shares of GLD, which was above its limit<br>2023-06-08 sold 180 shares of QQQ, which was above its limit<br>2023-07-11 recovered at a drawdown of 11.6% |
| `equal_weight` | 300 | 2020-03-12 tripped at a drawdown of 20.1%<br>2021-01-06 recovered at a drawdown of 0.0%<br>2022-09-23 tripped at a drawdown of 15.6%<br>2023-02-07 recovered at a drawdown of 6.4% |
| `inverse_volatility` | 176 | 2020-03-18 tripped at a drawdown of 15.5%<br>2020-08-06 recovered at a drawdown of 0.0%<br>2022-10-14 tripped at a drawdown of 15.2%<br>2023-02-07 recovered at a drawdown of 7.0% |

- **The rule after a trip worked.** In Stage 8's replay, `ewma` was halted from 2022-09-23 to
  2026-05-14, because `DIA` was above its limit. Here the rule sold a little of it, and trading went
  on after four and a half months. The rule was made for this case, so this is no independent proof.
- **Halts still cost time.** `historical_returns` was halted for about 300 sessions from 2022-04-22
  on. The rule sold four times before trading went on.

## Checks

- **Report:** the account of `regime` in memory had the value of the one in the database at all
  3,488 closes, to the cent.
- **Shuffle test:** its run with the real signal has the Sharpe ratio that Stage 6 reports, 0.649.
- **Hashes:** `data_hash` is `2fd4aa194cb7`, as the protocol demands. The settings are
  `fffa43487506`, and the `records_hash` of the main run is `9010019a4450`.
- **How it was run:** the blind run and the one with the changed future were started separately,
  next to the main run and with the same code, to save time. `python -m backtesting leaks` then
  found them finished and compared them. The computer slept for about 75 minutes during all three,
  and again for several hours during the blind run, which was also paused once for 4 minutes. They
  went on by themselves.
- **Time:** the main run took about 1 hour and 50 minutes with the others next to it, without the
  sleep. The report took 18 minutes and the shuffle test 16.

## Frozen for a forward test

The system is frozen at the commit above. Prices from 2027 on are the first that no stage has seen.
A forward test needs at least 252 sessions of them, so it is possible from early 2028 on. It must
use that commit and its settings, and even then it can only show large differences.
