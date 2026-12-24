# Stage 5 Monte Carlo Results

Measured on `aegis_research` (20 ETFs) at as-of `2026-12-04T21:00:00Z`, 2026-12-24, with
`python -m monte_carlo`: 10,000 antithetic paths, 21 sessions, seed 0, 1,260-session lookback, zero
expected simple return.

## Validation

| Check | Regime-conditioned | Regime-free |
| --- | --- | --- |
| Scenario key starts | `52a21123` | `e4797f54` |
| Largest mean error, standard errors | 0.62 | 0.0004 (pairs cancel) |
| Largest volatility error, relative | 1.9% | 1.7% |
| Largest correlation error | 0.031 | 0.035 |

These compare the 21-session horizon with exact moments. Repeating the regime run stored nothing new.

Simulated daily correlations against the historical matrix (regime-free, no antithetic sampling):
the largest gap over all pairs was 0.0169, 0.0108 and 0.0105 for 1,000, 10,000 and 100,000 paths. It
levels off at the deliberate covariance shrinkage (1.1%) rather than at zero.

**Runtime.** 10,000 paths x 50 assets x 252 sessions took 1.2-3.7 s for GBM and two regimes, against
a predeclared budget of 30 s, with about 1 GB peak memory.

## Effect of regimes on 21-session returns

| Instrument | Std dev, regime-free | Std dev, regimes | 5% quantile, regime-free | 5% quantile, regimes |
| --- | --- | --- | --- | --- |
| SPY | 5.05% | 6.90% | -8.10% | -11.04% |
| TLT | 4.48% | 5.16% | -7.16% | -8.19% |
| GLD | 5.73% | 5.57% | -9.12% | -8.86% |

The serving model put SPY in its high-volatility state with probability near one.

## Does regime conditioning forecast risk better?

Over 166 non-overlapping 21-session windows (2013-2026), using analytic covariances:

- **Against a static covariance: yes on log-volatility error** (t = -3.28 equal weight, -3.61 SPY,
  -2.06 for 60/40 SPY/TLT). The mean QLIKE gain was not significant.
- **Against a simple EWMA: no clear advantage.** EWMA was better on log-volatility error for equal
  weight and SPY at the original start dates; shifted start dates made the gap insignificant.

This agrees with Stage 3, where a persistence model without regimes beat the HMM.

## Limits

- The lookback of 1,260 sessions was chosen after seeing these comparisons. The t-statistics are not
  adjusted for the several lookbacks, portfolios and baselines tried.
- Shocks are Gaussian within a regime, so extreme losses are understated. The block bootstrap is an
  alternative, but it cannot produce a session worse than history.
- States describe SPY volatility. Gold and silver were calmer in SPY's stressed state.
- Antithetic sampling makes simulated volatility about half as efficient. Turn it off when
  estimating volatility.
- More paths reduce sampling error only, never errors in the model or its inputs.
