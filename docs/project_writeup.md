# EPL Market Pricing Model

> Revision note (December 2026). The numbers below come from a re-run after four fixes: an analytic gradient for the Poisson fit (the time-decay stage crashed on scipy 1.15), a weak prior on team parameters, train/test and validation splits cut on date boundaries, and a half-life grid extended to 3650 days plus no decay. The test set is now 837 matches instead of 836. The selected half-life changed from 1095 to 540 days, and the improved model's test log loss changed from 1.0124 to 0.9969. The earlier figures are in this file's git history.

## Overview

This project studies pre-match English Premier League 1X2 pricing as a probabilistic forecasting problem. The task is to estimate fair home, draw, and away probabilities from historical match results, compare those probabilities with bookmaker closing odds after removing vig, and evaluate whether a simple statistical model can keep up with a strong market benchmark.

That framing matters. The point is not to build a generic sports predictor or to search for a betting system by trial and error. Closing prices in a major football league are a useful benchmark because they aggregate information from many sources: team quality, injuries, recent form, schedule context, and public as well as professional opinion. A model that wants to say something interesting has to be judged relative to that price.

The repo currently contains a baseline Poisson team-strength model, a follow-up time-decayed version, an evaluation pipeline, four notebooks, and saved outputs for the held-out test set.

## Data and market benchmark

The data source is Football-Data.co.uk, using EPL seasons from 2014-15 through 2024-25. For the first version of the project, the retained fields are deliberately narrow:

- match date
- home team
- away team
- full-time home goals
- full-time away goals
- closing home, draw, and away odds (market-average closing `AvgC*` from 2019-20; Pinnacle closing `PSC*` before that)

Bookmaker odds are converted into implied probabilities with `1 / odds`, then normalized so the three outcomes sum to one. This removes the bookmaker margin and produces a no-vig market probability vector. Throughout the project, that no-vig closing market is the main benchmark.

This benchmark is much stronger than a naive accuracy baseline. It is entirely possible for a model to look reasonable in isolation and still be weak relative to the market. That is why the core question is not “does the model make plausible predictions?” but “how close does it get to the market, and where does it fall short?”

## Baseline model

The baseline is a standard Poisson attack/defense model with home advantage. Each team has an attack parameter and a defense parameter, and the home side receives an additive home-advantage term on the log scale. Expected goals are defined as

`lambda_home = exp(home_advantage + home_attack + away_defense)`

`lambda_away = exp(away_attack + home_defense)`

Once those expected goals are set, independent Poisson distributions are used for home and away scoring. The scoreline grid is then summed into home-win, draw, and away-win probabilities.

This model is intentionally simple. It is transparent, quick to fit, and easy to interpret. It also gives a natural starting point for diagnostics, since any weaknesses are easier to locate in a model with a small number of moving parts.

## Evaluation design

The project uses a chronological train/test split. Future matches are never allowed to influence the fit for earlier ones. On the held-out test set, forecasts are judged with:

- log loss
- Brier score
- calibration
- comparison with no-vig market probabilities
- a simple edge-based backtest

Log loss and Brier score both matter because they emphasize different aspects of probability quality. Log loss punishes overconfident errors more strongly. Brier score is often easier to interpret because it is based on squared error across the full 1X2 vector. Calibration checks whether predicted probabilities line up with long-run frequencies.

The backtest is intentionally simple: for each match, compare model and market probabilities, identify the largest positive model-minus-market edge, and place one bet only if that edge clears a threshold. This is not meant to be a production betting framework. It is mainly a diagnostic to see whether apparent disagreement with the market translates into anything economically convincing.

## What the baseline analysis found

The baseline produces coherent probabilities, but the closing market is still materially stronger on the held-out sample. The main test-set results are:

- baseline log loss: `1.0340`
- market log loss: `0.9321`
- baseline Brier: `0.6171`
- market Brier: `0.5499`
- baseline backtest ROI at a 2% edge threshold: `-20.1%`

Those headline numbers already say the model is not competitive with the market. The more useful question is why.

The diagnostic notebook points to three important patterns.

First, the baseline deteriorates as the test window moves farther from the training sample. Performance is noticeably worse by the latest season. That is a strong sign that static team strengths fitted over a long historical window are becoming stale.

Second, draws remain difficult. The baseline slightly overprices draws on average relative to realized draw frequency and the market. That is not unusual for simple football models, but it is still a useful clue about what the model is missing.

Third, the baseline is weakest precisely where it disagrees most with the market. Large apparent “edges” are not translating into better forecast quality. In other words, many of the model’s strongest deviations from the market look more like noise or structural misspecification than hidden information.

Those findings matter because they turn the next model choice into an evidence-based decision. A Dixon-Coles adjustment would be reasonable if draw and low-score dependence were the dominant failure mode. But the results point more clearly to stale parameters over time.

## Improved model: time-decayed Poisson estimation

The next model keeps the same Poisson team-strength structure and changes only one thing: older matches receive less weight during estimation. The weight for a match is exponential in its age:

`weight = exp(-log(2) * age_in_days / half_life)`

This means recent matches count more, while older seasons still contribute but with a smaller influence. The half-life is chosen on a chronological validation split inside the training sample, which keeps the model-selection process aligned with the no-leakage design of the project. The candidates are 180, 365, 540, 730, 1095, 1460, 1825, 2555 and 3650 days, plus no decay.

The selected half-life in the current run is `540` days. Validation log loss has an interior minimum there (`results/model_selection.csv`). Scoring every candidate on the test set, as a diagnostic only, shows that even shorter half-lives would have done better there (`results/half_life_sensitivity.csv`). One likely reason is that the tuning data ends right after the 2020-21 season, which was played mostly without crowds and had almost no home advantage. A short half-life weights that season heavily.

## Did it help?

Yes, clearly relative to the static fit, but not nearly enough to catch the market.

Held-out comparison:

- baseline log loss: `1.0340`
- improved log loss: `0.9969`
- market log loss: `0.9321`
- baseline Brier: `0.6171`
- improved Brier: `0.5940`
- baseline ROI at 2% edge threshold: `-20.1%`
- improved ROI at 2% edge threshold: `-15.0%`

A paired bootstrap over test matches (`results/log_loss_bootstrap.csv`) puts the improved-minus-baseline log-loss difference at -0.037 (95% interval -0.048 to -0.027). It puts the improved-minus-market difference at +0.065 (0.045 to 0.085).

The direction of change is consistent across the main metrics. The improved model is better than the baseline on log loss, Brier score, accuracy, and the simple backtest. The gain is especially visible in the later part of the test window, which is exactly where the baseline was struggling most.

At the same time, the market still remains clearly ahead. Time decay improves the model, but it does not produce a market-beating signal.

## Interpretation

The main value of the project is not that it “finds profitable bets.” It is that it treats the problem seriously:

- a transparent baseline
- a strong benchmark
- proper chronological evaluation
- diagnostics that identify failure modes
- one targeted improvement justified by the analysis

That makes the repo more credible than a larger system with many moving parts and weak evaluation discipline. The results suggest that a basic Poisson framework contains some useful signal, but the closing market remains hard to beat and likely absorbs information far beyond historical goals alone.

## Limitations and next steps

Several important pieces are still outside the model:

- player availability and injuries
- managerial and tactical changes
- rolling or match-by-match re-estimation
- explicit low-score dependence adjustments
- broader market structure beyond 1X2

Among plausible next steps, a Dixon-Coles adjustment and a rolling or recursively refit time-decayed framework are both reasonable. The key is to preserve the project’s current discipline: add one change at a time, keep the benchmark fixed, and let the out-of-sample results decide whether the change mattered.

## Conclusion

This project treats EPL pricing as a probabilistic modeling problem with a market benchmark. A simple Poisson team-strength model provides a clean starting point, but it trails the no-vig closing market. Diagnostic analysis shows that the biggest weakness is stale team strengths over time, which motivates a time-decayed extension. That extension improves the forecast modestly while leaving the broader conclusion intact: the market is strong, transparent statistical models can still be informative, and careful evaluation matters more than optimistic storytelling.
