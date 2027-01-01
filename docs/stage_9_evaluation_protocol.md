# Stage 9 Evaluation Protocol

Fixed on 2026-12-31, before any walk-forward run on real prices. The dates and numbers are locked in
[`evaluation/protocol.py`](../backtesting/evaluation/protocol.py). Anything added once results are
known will be labelled as added afterwards.

## Questions

1. **Does the whole system run through the full history by itself, and without using the future?**
   This decides whether Stage 9 passes, see [Exit test](#exit-test).
2. **Does it matter on which days the regime signal shows high risk?** This is the one statistical
   test.
3. **How did the system do?** This is description, not a test.

The answers will be reported whatever they are.

## Data and dates

- **Same as Stages 6 to 8:** the 20 ETFs, the 166 decision dates from 2013-01-03 to 2026-10-14 and
  the 3,486 daily returns from 2013-01-07 to 2026-11-13. The returns must have the `data_hash` of
  those stages, which starts with `2fd4aa194cb7`. No date is dropped.
- **Prices** come from 20 stored raw files and go into a separate, empty database. `protocol.py`
  names each file by its SHA-256, because the `data_hash` only covers returns, not opening prices,
  volumes, dividends or splits.
- **Settings** are those that ship with every stage. One hash over all of them is locked, so a
  changed setting is noticed.

| What is learned | From which sessions | Renewed |
| --- | --- | --- |
| Regime model | All earlier ones, at least 504 | Every 63 sessions |
| Forecast model | All earlier ones: at least 1,512 to train, and the last 252 to decide when to stop | Every 252 sessions |
| Risk estimate | The last 1,260 | On every date |

## The run

On each decision date, the run does what a person would do with the commands of Stages 1 to 8. The
nine steps are in [`contracts.py`](../backtesting/contracts.py): prices, features, regimes, account,
forecasts, scenarios, portfolio, risk check and orders. In between, the account is settled after
every close.

**After a trip of the kill switch** a person has to decide. Nobody can say what a person would have
done, so a fixed rule does it. It acts on every decision date that is at least 63 sessions after the
trip, until trading goes on:

| At the close | The rule |
| --- | --- |
| An ETF is above its limit of 25% | Sells it down to 22.5% of the account and waits for the next date |
| No ETF is | Asks for the recovery. If the engine allows it, trading goes on with the portfolio of the next date |

- **The engine still decides** by its usual conditions, about the sale and about the recovery. What
  it refuses is tried again on the next date.
- **Portfolios** are made, judged and stored during a halt too, but not traded.
- **Corrected on 2026-12-31**, while the runner was built and before any result of a run on real
  prices was known: this said that the portfolio of the same date is traded after a recovery. The
  engine refuses that, because it only trades what was decided after the recovery. The engine stays
  as it is, and the accounts in memory follow the same rule.
- **Not independent of earlier results:** the 63 sessions are the rule of Stages 7 and 8. The sale
  was added after seeing Stage 8's replay, where `DIA`, at 25% to 28% of the account, kept `ewma`
  from trading for three and a half years.

## Strategies

- **`regime`**, the default, is the run on the database.
- **Eight strategies are compared** in accounts that are kept in memory, with the same orders,
  costs, limits and rule: `regime` again, the other six of
  [Stage 6](stage_6_evaluation_protocol.md), and `forecast`. The regime limits apply only to those
  that use regimes. Both runs of `regime` must have the same value at every close, to the cent.

**`forecast` is new.** It is `ewma` with another risk estimate: the regime-free correlations, and
for each ETF the volatility that Stage 4's LSTM forecasts for the next five sessions.

- **Holding period:** the forecast is used for all 21 sessions, and is "at least normal" as in
  Stage 6.
- **Correction:** the LSTM forecasts a logarithm, so the variance that follows from it is too low on
  average. It is multiplied by the average of `exp(2 × error)` over all earlier test forecasts whose
  five sessions are over ([Duan, 1983][duan]).
- **Approval without hindsight:** Stage 4 approved all its models with the results of all years.
  Here the model of a year may act only if the models before it had a lower mean squared error than
  persistence and ridge, on all their test forecasts whose five sessions were over when it was
  trained. The first model has none before it, so no forecast can act before 2016-05-05. That leaves
  126 of the 166 dates. Without an approved forecast, normal risk is used.
- **Known beforehand:** the LSTM beat both in every test year, so approval is expected from the
  first possible date on.

## What is reported

For every strategy, after costs, over the whole time, the COVID crash and 2022:

| Measure | Definition |
| --- | --- |
| Sharpe ratio | Mean daily return above SHY, divided by the standard deviation of that difference, times √252 |
| Sortino ratio | The same mean, divided by the root mean square of the shortfalls below SHY (0 on all other days), times √252 |
| Worst drawdown | The largest fall from an earlier highest value, at closes |
| Turnover and cost | Per year, one-way, as shares of the account |
| Exposure over time | At every close: the shares in equity, bond, commodity and cash, and the one-day VaR at 99% |

- **Uncertainty:** 95% intervals for the Sharpe and the Sortino ratio, from Stage 6's block
  bootstrap. On made-up returns with changing volatility they held the true ratio 94% of the time.
  A worst drawdown happens once, so it gets no interval.
- **Made precise on 2027-01-01**, while the report was built and before any result on real prices
  was known: the intervals and the deflated Sharpe ratio are only given for the whole time. The
  COVID crash is 51 sessions, which are fewer than three blocks of 21, and 2022 is twelve. An
  interval from so few blocks would look more certain than it is.
- **The best of eight looks better than it is.** The [deflated Sharpe ratio][deflated] corrects for
  that. It is the confidence that the true ratio is above 0.39, which is what the best of eight
  strategies without any skill would reach by luck over this time. The eight are similar, so this is
  strict: the best of eight made-up strategies without skill got above 95% in 1% of the trials.
- **Known beforehand:** a Sharpe ratio of 0.65, as in Stage 6, gives a confidence of about 83%. For
  95%, the ratio would have to be at least 0.84.
- **Every report names** the Git commit, the `data_hash` and the hash of the settings behind it.

## The test: the regime signal on the wrong days

- **Signal:** the probability of the volatile regime, as it was known at each of the 3,466 closes
  from the first decision date to the last.
- **Shifted:** on every date, `regime` gets the probability of another day instead, a fixed number
  of sessions later. After the last session comes the first again. Everything else stays. The
  strategy then cuts risk about as often as before, only at other times.
- **1,000 shifts** are spread evenly from 252 to 3,214 sessions, so none is nearly the real signal.
- **Calculation:** Stage 6's, in which every portfolio is traded. Halts of the kill switch would add
  chance: with them, the effect was found less often in made-up markets.
- **Deciding measure:** the Sharpe ratio after costs. The p-value is one plus the number of shifted
  runs that do at least as well as the real one, divided by 1,001.

| Shifted runs at least as good | Conclusion |
| --- | --- |
| At most 49 (p-value up to 5%) | The days of the signal mattered |
| 50 or more | No sign that they mattered |

How often this test finds something was tried on made-up markets, with 99 shifts each:

| Return of stocks in the calm / volatile regime | Found in |
| --- | --- |
| +22% / -40% a year | 35 of 40 markets |
| +16% / -20% a year | 25 of 40 |
| +7% / +7% a year, so only the risk differs | 11 of 40 |
| +22% / -40% a year, but with the signal of another market | 3 of 40, where chance alone gives 2 |

- **So "no sign" is not proof.** A real but moderate effect is often missed. Stage 6 found hardly
  any difference between `regime` and `ewma`, so a clear result is not expected.
- **"Mattered" is not proof either.** It shows that the system reacts to its signal, not that
  regimes predict returns.
- **Reported next to it, not tested:** the same count for the volatility of the strategy and for the
  error of its risk estimate (the mean squared error of the logarithm of equal weight's volatility
  over each holding period). In the first three rows, both noticed the signal in all 120 markets.
  They show that the signal is used and says something about risk. The Sharpe ratio shows whether
  that paid off.

**Made precise on 2027-01-01,** while the test was built and before any result on real prices was
known:

- **Two regimes:** the shipped settings have exactly two, so the calm one gets the rest of the
  probability. Any other number is refused.
- **Signal of a session:** it comes from the risk estimate that Stage 6 would have made at that
  close. So does the decision which regime is the volatile one.
- **Unusable regimes** mean normal risk, as in Stage 6. This holds for a decision whose own regimes
  are unusable, and for one that gets its signal from a session without usable regimes.
- **Error of the risk estimate:** what happened is the root of the sum of equal weight's squared
  daily returns over the 21 sessions in which the portfolio is held.
- **Made-up markets:** the numbers describe daily log returns, every market begins in the calm
  regime, and cash earns nothing. The seeds are 9001 to 9020 with their own signal, and 9021 to 9040
  with the signal of the markets 9041 to 9060.

**The test is tested too,** on made-up markets with 12 stocks and 8 bonds, normally distributed
returns and the numbers in `protocol.py`. The volatile regime lasts 40 sessions on average, and
stocks lose 40% a year in it. The signal is the probability that follows from the returns of one
stock up to each close, for someone who knows these numbers. There are 19 shifts per market, and
"found" means that the real signal beats all of them.

| 20 markets each | Must be found in |
| --- | --- |
| With their own signal | at least 12, about 17 expected |
| With the signal of another market | at most 4, about 1 expected |

## Leakage tests

Two runs that know the same prices up to a date must store the same up to that date.

| Test | What must hold |
| --- | --- |
| **Blind run** | A second run starts with an empty database and gets each session's prices only when it reaches it. It cannot see the future. All its records must be the same as those of the main run |
| **Changed future** | Every rise after 2020-03-09 becomes an equal fall, and every fall a rise. All records up to that date must stay the same |
| **Planted leaks** | One leak at a time is built in on purpose, on a short made-up history. The comparison with a blind run must name the step with the leak as the first that differs |

| Step | Planted leak |
| --- | --- |
| Features | A volatility includes the next session's return |
| Regimes | The model is trained on the whole history |
| Forecasts | Models are approved by the results of all years |
| Portfolio | The risk estimate includes the next session |

**Made precise on 2026-12-31**, while the tests were built and before the full run on real
prices. All of it makes the tests stricter than the table says, or states their limit:

- **Equal** means the same factor: a price that rose by a factor of 1.25 falls by it. Volumes are
  changed in the same way, and there are no dividends or splits after the date.
- **The blind run** settles each session before it gets the prices of the next one. What is settled
  after the last decision date is compared too.
- **Models:** each run trains its own and cannot read those of another.
- **Between two dates,** features and regimes are calculated together at the later one, in every
  run. A look ahead that stays between them would be the same in all three. So a test on the
  made-up market also calculates them session by session, which must give the same.

## Exit test

Stage 9 passes when:

1. One command works through all 166 dates without anyone stepping in. Every step has a record for
   every date, every session is settled, and our books always match the broker's.
2. The blind run and the run with the changed future agree with the main run, and all four planted
   leaks are found.
3. The shuffle test passes its own test on the made-up markets.

Good returns are not a condition, and neither is the result of the shuffle test on real prices.

## Known limits

- **These years are not untouched.** Every stage was built and chosen on them, so the results
  describe the past and predict nothing. Prices from 2027 on can be the first clean test. For that,
  the system is frozen at the commit of the full run. It needs at least 252 sessions, and even then
  it can only show large differences.
- **Only ETFs that still exist** are traded, which can make the past look better than it was.
- **One snapshot:** all prices were fetched on 2026-12-06, so later corrections are in them from the
  start.
- **2008 is missing,** because the first decision needs five years of returns. Stages 7 and 8 replay
  it with equal weight.
- **Costs are assumed,** see the [Stage 8 results](stage_8_evaluation_results.md).
- **One schedule of dates.** Other days would give other results.
- **The rule after a trip is an assumption.** It never sells to lower the risk of the account as a
  whole, so a halt can last as long as the drawdown stays above 15% and the one-day VaR above 1.25%.
  It also lasts as long as an ETF is above its limit and the engine refuses the sale, because the
  account would lose more without it. This was found on a made-up market on 2027-01-01. The rule
  stays as it is.
- **The shifted runs are not independent,** because the signal changes slowly. This does not make
  the test find more than it should, but it makes a p-value near 5% less certain than 1,000 runs
  suggest.

- **The counts for volatility and for the error of the risk estimate are not p-values.** With the
  signal of another market, chance should give 9.5 of 19 on average. The Sharpe ratio had 10.3, but
  volatility 14.7 and the error 5.8. Both regimes then look almost equally risky, so the name
  "volatile" moves from one to the other, and the shifted runs carry slightly more extra risk. The
  effect is tiny: a volatility of 11.01% instead of 10.95%. Found in the check on made-up markets on
  2027-01-01, and explained from 3 of the 40.

[deflated]: https://papers.ssrn.com/abstract=2460551
[duan]: https://doi.org/10.2307/2288126
