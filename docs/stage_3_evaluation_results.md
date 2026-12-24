# Stage 3 Regime Evaluation Results

These are measured results of the Stage 3 evaluation report
(`regime_detection/evaluation/report.py`) on three liquid ETFs. The reports themselves are written to
the git-ignored `data/reports/stage_3/`. This file records what is needed to reproduce them and the
numbers they contained.

Short answers:

- **Do 2-5 states beat one state out of sample?** Yes, on held-out log-likelihood. Every state
  count from 2 to 5 had a higher mean held-out log-likelihood than the one-state baseline for SPY,
  QQQ and TLT, and was better in 155 of 156 fold comparisons. The baseline is an iid Gaussian,
  though, and emission column 0 is very persistent. Most of this gain is therefore expected from
  persistence alone. It is not evidence of distinct economic regimes or of trading value (see
  [Interpretation](#interpretation)).
- **Do they beat a persistence-aware baseline?** No. A Gaussian VAR(1), which has memory but no
  regimes, had a higher mean held-out log-likelihood than every state count on all three
  instruments (see [Persistence-aware baseline](#persistence-aware-baseline)).
- **Were restarts stable?** Yes for 2 states on all three instruments, and for 3 states on TLT.
  No for 3-5 states on SPY and QQQ, and 4-5 states on TLT: with 5 restarts per fit only 1-6 of 8
  seeds reached the best likelihood, and their parameters and Viterbi paths differed. The
  BIC-selected state count, on the other hand, was the same (5) for every seed and fold.

## Inputs

- Code: commit `8889cdf` (`feat(regime-detection): add Stage 3 evaluation report and CLI`). Later
  commits on the branch change only the notebook and docs.
- Database: `aegis_research`, read through the report's read-only session
  (`default_transaction_read_only=on`). Nothing was written.
- As-of: `2026-12-04T21:00:00Z`. Features were read with `FeatureRepository.read_as_of`.
- Emission features, in column order:
  - `rolling_annualized_volatility_20d` v2,
    `19d6846730504c70ef00ba2a0ea9cc1a60ca6488065ebe6a44ff470178c8c22a`
  - `adjusted_log_return_1d` v2, `49e9b480dcaa442214c041cd76379fe746178b0822feb0d2e8e3164edcd7418c`
- Configuration: report defaults, config hash
  `cd9d1a00b7d09f156ef6c1b3ccd7f4a51ee60b2854e16e9045a13fd3a354befd`.
  - State counts 1-5.
  - The first 1260 rows are the training window. Then 13 expanding-window folds, each testing the
    next 252 rows.
  - Primary seed 0 with 5 restarts per fit.
  - Stability seeds 0-7, each fitted with 1 restart and with 5 restarts.
  - EM `max_iter` 100, `tol` 1e-4. Restart tolerance 1e-4 per observation (0.126 log-likelihood
    units on 1260 rows). Ordering gap 0.05.

## Commands

Run from the repository root. Set `AEGISQUANT_ENV=dev` and point the `AEGISQUANT_DATABASE_*`
variables at the research database:

```
python -m regime_detection.evaluation --symbol SPY --as-of 2026-12-04T21:00:00Z --workers 6
python -m regime_detection.evaluation --symbol QQQ --as-of 2026-12-04T21:00:00Z --workers 6
python -m regime_detection.evaluation --symbol TLT --as-of 2026-12-04T21:00:00Z --workers 6
```

Wall times were 718 s, 545 s and 384 s on an 8-CPU machine shared with other jobs; the test suite
was running during the SPY run. An earlier SPY run of the same configuration took 548 s. It gave the
same data hash, and its summary, restart-stability and stress tables matched exactly.

## Data

| Symbol | instrument_id | Rows | First `bar_end_at` | Last `bar_end_at` | Warmup dropped | `data_hash` |
| --- | --- | --- | --- | --- | --- | --- |
| SPY | 1 | 4742 | 2008-01-31 | 2026-12-04 | 20 | `acccbb62967c889a9a6d835f766cf1ebb95c5ca0546240156e7d096b26f88097` |
| QQQ | 2 | 4742 | 2008-01-31 | 2026-12-04 | 20 | `8d6eff1c521df7ceb78dd2957a657de1593f16adca80192a1ae57618bf329d21` |
| TLT | 8 | 4742 | 2008-01-31 | 2026-12-04 | 20 | `f0b90b715ca39453ac6882f7e8443666a2f02c607e164b86bdbd36082bd6afbb` |

- Training window: 2008-01-31 to 2013-01-31.
- Held-out span: 3276 rows, 2013-02-01 to 2026-02-10.
- The last 206 rows (after 2026-02-10) fall in no test block, because the schedule uses only
  complete 252-row blocks.

## Held-out log-likelihood versus one state

Gain is the held-out log-likelihood per test observation minus the one-state value on the same fold.

| Symbol | States | Mean gain | Median | Min | Max | Folds improved |
| --- | --- | --- | --- | --- | --- | --- |
| SPY | 2 | 0.9729 | 1.0472 | -0.1855 | 1.8972 | 12/13 |
| SPY | 3 | 1.4473 | 1.4227 | 0.1885 | 2.6476 | 13/13 |
| SPY | 4 | 1.6762 | 1.6343 | 0.7762 | 2.9850 | 13/13 |
| SPY | 5 | 1.8834 | 1.7333 | 1.2438 | 3.4801 | 13/13 |
| QQQ | 2 | 0.8233 | 0.7412 | 0.4994 | 1.6933 | 13/13 |
| QQQ | 3 | 1.2214 | 1.1200 | 0.5718 | 2.1538 | 13/13 |
| QQQ | 4 | 1.4032 | 1.3905 | 0.8044 | 2.4510 | 13/13 |
| QQQ | 5 | 1.6002 | 1.4577 | 0.9912 | 3.0353 | 13/13 |
| TLT | 2 | 0.5566 | 0.6186 | 0.1737 | 0.8373 | 13/13 |
| TLT | 3 | 0.9163 | 0.8470 | 0.4185 | 1.7028 | 13/13 |
| TLT | 4 | 1.1665 | 1.1027 | 0.4993 | 2.1038 | 13/13 |
| TLT | 5 | 1.3121 | 1.2279 | 0.6767 | 2.1744 | 13/13 |

One fold comparison went the other way: SPY with 2 states in fold 10 (test 2022-02-03 to
2023-02-03), at -0.1855 per observation. The largest gain was in fold 8 (test 2020-02-05 to
2021-02-03) for every instrument and state count except TLT with 2 states, whose largest gain was
in fold 5.

## Persistence-aware baseline

`regime_detection.evaluation.baselines.var1_predictive_ll` fits a first-order vector autoregression
with diagonal Gaussian residuals on each fold's training rows and scores the same test rows one step
ahead, in the same standardized units. It was added after the reports above and measured separately
on the same data hashes and folds. Values are gains over one state per observation.

| Symbol | VAR(1) mean | Median | Min | Max | Folds improved | Best HMM mean (5 states) |
| --- | --- | --- | --- | --- | --- | --- |
| SPY | 2.1913 | 2.1869 | 1.5645 | 2.6280 | 13/13 | 1.8834 |
| QQQ | 2.0690 | 2.0104 | 1.4788 | 2.7529 | 13/13 | 1.6002 |
| TLT | 1.9769 | 1.8406 | 1.5288 | 3.6248 | 13/13 | 1.3121 |

The HMM's gain over one state is therefore not evidence of regimes beyond persistence. Regime
probabilities remain a descriptive input whose value has to be shown in a downstream task. The
materialization default is two states because only that count was restart-stable on all three.

## State-count selection

| Criterion | SPY | QQQ | TLT |
| --- | --- | --- | --- |
| Training-window BIC, primary seed | 5 | 5 | 5 |
| Training-window BIC, 8 seeds | 5 in 8/8 | 5 in 8/8 | 5 in 8/8 |
| Fold training BIC, 13 folds | 5 in 13/13 | 5 in 13/13 | 5 in 13/13 |
| Best held-out log-likelihood, 13 folds | 5 in 13/13 | 5 in 13/13 | 5 in 10/13 (4 in 3) |

For every instrument and seed, BIC was still decreasing at 5 states, the largest count tested. The
sweep never reached a BIC minimum. The agreement shows the ranking is robust; it does not show that
there are five regimes.

## Restart stability (training window, 8 seeds)

- "At best" counts the seeds whose final log-likelihood is within 0.126 of the best seed in the
  same row.
- "Spread" is the best minus the worst final log-likelihood.
- "Min Viterbi" is the lowest pairwise agreement of in-sample Viterbi paths.
- "Ambiguous" means some fit had adjacent feature-0 variances within 5%, so state-by-state
  parameter comparison is unreliable.

| Symbol | States | Restarts | Converged | At best | Spread | Min Viterbi | Ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPY | 2 | 1 | 8/8 | 5/8 | 0.8883 | 0.9921 | no |
| SPY | 2 | 5 | 8/8 | 8/8 | 6.30e-06 | 1.0000 | no |
| SPY | 3 | 1 | 8/8 | 1/8 | 29.5851 | 0.6381 | no |
| SPY | 3 | 5 | 8/8 | 2/8 | 30.0445 | 0.6381 | no |
| SPY | 4 | 1 | 8/8 | 2/8 | 61.1278 | 0.1365 | yes |
| SPY | 4 | 5 | 8/8 | 1/8 | 19.1254 | 0.2619 | yes |
| SPY | 5 | 1 | 7/8 | 1/8 | 376.4303 | 0.1151 | no |
| SPY | 5 | 5 | 8/8 | 4/8 | 134.4377 | 0.3452 | no |
| QQQ | 2 | 1 | 8/8 | 8/8 | 2.68e-06 | 1.0000 | no |
| QQQ | 2 | 5 | 8/8 | 8/8 | 1.27e-06 | 1.0000 | no |
| QQQ | 3 | 1 | 8/8 | 1/8 | 2.2010 | 0.7944 | no |
| QQQ | 3 | 5 | 8/8 | 3/8 | 2.2010 | 0.7944 | no |
| QQQ | 4 | 1 | 8/8 | 1/8 | 16.6476 | 0.8841 | no |
| QQQ | 4 | 5 | 8/8 | 6/8 | 16.6476 | 0.8841 | no |
| QQQ | 5 | 1 | 8/8 | 5/8 | 10.8570 | 0.8714 | no |
| QQQ | 5 | 5 | 8/8 | 4/8 | 9.7778 | 0.3667 | no |
| TLT | 2 | 1 | 8/8 | 8/8 | 3.35e-06 | 1.0000 | no |
| TLT | 2 | 5 | 8/8 | 8/8 | 1.35e-06 | 1.0000 | no |
| TLT | 3 | 1 | 8/8 | 8/8 | 1.89e-05 | 1.0000 | no |
| TLT | 3 | 5 | 8/8 | 8/8 | 1.00e-05 | 1.0000 | no |
| TLT | 4 | 1 | 7/8 | 8/8 | 5.40e-05 | 1.0000 | no |
| TLT | 4 | 5 | 5/8 | 5/8 | 14.7681 | 0.9087 | no |
| TLT | 5 | 1 | 8/8 | 2/8 | 261.3359 | 7.94e-04 | yes |
| TLT | 5 | 5 | 8/8 | 4/8 | 11.6984 | 0.4246 | yes |

Each row's "best" comes from its own fits. The 4-state TLT row shows why that matters:
- All single-restart seeds agreed, at a log-likelihood of -2104.68.
- The 5-restart fits reached -2083.89.
- So the single-restart agreement was agreement on a worse optimum.

Some fits stopped at the 100-iteration cap without converging. These include the primary-seed
4-state TLT fit in the BIC sweep and 3 of the 8 five-restart 4-state TLT fits.

## Stress windows (qualitative diagnostics, not ground truth)

These are walk-forward filtered probabilities: each row comes from the fold model fitted only on
earlier rows. The table gives the mean probability of the canonical highest-variance state inside
each window and over the rest of the held-out span. The COVID window has 51 rows, the 2022 window
251 rows, and the rest of the span 3225 or 3025 rows respectively. The windows were chosen by hand.
This is a description, not a test.

| Symbol | States | 2020-02-19 to 2020-04-30, inside / outside | 2022-01-03 to 2022-12-30, inside / outside |
| --- | --- | --- | --- |
| SPY | 2 | 0.9412 / 0.2090 | 0.8880 / 0.1650 |
| SPY | 3 | 0.8839 / 0.0821 | 0.5072 / 0.0603 |
| SPY | 4 | 0.8728 / 0.0352 | 0.0352 / 0.0493 |
| SPY | 5 | 0.7799 / 0.0095 | 0.0180 / 0.0218 |
| QQQ | 2 | 0.9422 / 0.2806 | 0.9992 / 0.2321 |
| QQQ | 3 | 0.9325 / 0.2034 | 0.9052 / 0.1574 |
| QQQ | 4 | 0.8864 / 0.1070 | 0.5443 / 0.0839 |
| QQQ | 5 | 0.8420 / 0.0450 | 0.1463 / 0.0500 |
| TLT | 2 | 0.8618 / 0.3645 | 0.9824 / 0.3217 |
| TLT | 3 | 0.7596 / 0.1202 | 0.6678 / 0.0855 |
| TLT | 4 | 0.6552 / 0.0554 | 0.4909 / 0.0294 |
| TLT | 5 | 0.6542 / 0.0578 | 0.4544 / 0.0349 |

- The highest-variance state was more probable inside the 2020 window than outside, for every
  instrument and state count.
- The same held for 2022 except SPY with 4 and 5 states. There the top state is a rare tail state
  (training-window mean 20-day volatility 0.528 and 0.529, training occupancy 0.129), and it was not
  elevated in 2022.

## Interpretation

- **Persistence.** Column 0 is a 20-day rolling volatility, and consecutive values share 19 of 20
  returns. Its lag-1 autocorrelation over all 4742 rows is 0.993 for SPY, 0.991 for QQQ and 0.988
  for TLT. The daily return's is -0.103, -0.090 and -0.030. An iid one-state model cannot use that
  persistence, and any HMM with sticky states can. So the measured gain shows that a persistent
  state model predicts these emissions better than an iid Gaussian. It does not show the states are
  economically meaningful, and a persistence-aware VAR(1) without regimes predicts them better.
- **Number of states.** Held-out gain still rose from 4 to 5 states on average, and BIC kept
  falling. More states keep helping, which fits the same explanation: the states increasingly
  approximate a continuous, persistent volatility process.
- **Stability.** Two-state fits are reproducible. Fits with 3-5 states have several local optima
  that 5 restarts do not resolve reliably. Their state parameters, occupancy and Viterbi paths
  should not be treated as stable labels.

## Limitations

- Fold models, walk-forward probabilities and the stress table use one seed (0) with 5 restarts
  per fit. Given the stability table, k >= 3 numbers could differ with another seed.
- Emissions are diagonal Gaussian. This report does not evaluate other emission families.
- EM has no transition prior. During development, a synthetic example whose training window held
  only one regime switch learned an absorbing state, and its next fold lost about 162 per
  observation. None of these real-data folds collapsed like that: the minimum fold gain was -0.19.
- Data are the current canonical snapshot replayed in event time, as in Stage 2. Vendor price
  revisions would change the data hashes.

## Autocorrelation check

The lag-1 autocorrelations were measured separately with the same point-in-time read, using a
read-only engine as in the report:

```python
import numpy as np
from regime_detection.evaluation.report import load_emissions
from regime_detection.features import DEFAULT_EMISSION_FEATURES

matrix, _ = load_emissions(engine, "SPY", AS_OF, DEFAULT_EMISSION_FEATURES)
values = np.asarray(matrix.values)
[np.corrcoef(values[:-1, c], values[1:, c])[0, 1] for c in range(values.shape[1])]
```
