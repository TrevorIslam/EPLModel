# EPL 1X2 Pricing vs the Closing Market

Can a transparent goals-based model price English Premier League matches (home / draw / away) as well as the betting market? I fit a Poisson attack/defense model to 11 seasons of results, added time-decay weighting, and scored its probabilities against vig-free bookmaker closing odds on held-out matches.

Short answer: time decay helps a lot relative to a static fit, but the market is still clearly better, and a simple value-betting backtest loses money at every edge threshold I tried.

## Data

- Source: [Football-Data.co.uk](https://www.football-data.co.uk/) EPL CSVs, seasons 2014-15 to 2024-25 (`data/raw/`).
- 4,180 matches, 2014-08-16 to 2025-05-25 (`data/processed/epl_matches_standardized.csv`).
- Fields used: date, teams, full-time goals, and closing 1X2 odds. `src/epl_model/data.py` takes the first available closing-odds trio: market-average closing odds (`AvgC*`) exist from 2019-20 on; for 2014-15 to 2018-19 the file uses Pinnacle closing odds (`PSC*`). Odds are only used for the benchmark and the backtest, never for fitting, and every test-set match uses `AvgC*`.

## Method

**Model.** Each team has an attack and a defense parameter (log scale, sum-to-zero), plus one home-advantage term:

```
lambda_home = exp(home_adv + attack[home] + defense[away])
lambda_away = exp(attack[away] + defense[home])
```

Goals are independent Poisson. The 1X2 probabilities come from summing an 11 x 11 scoreline grid (0-10 goals each side, renormalized). Parameters are fit by weighted maximum likelihood with L-BFGS-B and an analytic gradient (`src/epl_model/model.py`). A weak Gaussian prior (sd 1 on the log-rate scale) on team parameters keeps a team seen in only one or two matches from getting a divergent estimate.

**Time decay.** Match weight is `exp(-ln 2 * age_days / half_life)`, with age measured from the last training date. The half-life is picked from {180, 365, 540, 730, 1095, 1460, 1825, 2555, 3650 days, no decay} by log loss on a chronological validation split (last 20% of the training data) (`src/epl_model/improved_model.py`).

**Market benchmark.** Implied probabilities `1/odds` are divided by their sum (proportional vig removal), so the three outcomes sum to 1.

**Evaluation.** Chronological 80/20 split cut on a date boundary, so no match day is in both sets. The model is fit once on the training data (no rolling refit). Metrics: multiclass log loss, Brier score (summed over the 3 outcomes), accuracy, calibration tables, a paired bootstrap of log-loss differences, and a flat-stake backtest: for each match, bet 1 unit on the outcome with the largest model-minus-market probability edge if that edge is above a threshold.

## Results

Test set: 837 matches, 2023-04-16 to 2025-05-25 (`results/split_context.csv`). Selected half-life: 540 days (`results/model_selection.csv`).

| Test set (837 matches) | Poisson, no decay | Poisson, 540-day half-life | No-vig closing market |
|---|---|---|---|
| Log loss | 1.0340 | 0.9969 | 0.9321 |
| Brier score | 0.6171 | 0.5940 | 0.5499 |
| Accuracy | 49.5% | 52.1% | 58.3% |
| Backtest at 2% edge | 770 bets, ROI -20.1% | 751 bets, ROI -15.0% | n/a |

Sources: `results/baseline_vs_improved_evaluation.csv`, `results/baseline_vs_improved_backtest.csv`.

Paired bootstrap over test matches, 5,000 resamples (`results/log_loss_bootstrap.csv`), mean log-loss difference with 95% interval:

- time-decayed minus no decay: -0.037 [-0.048, -0.027], so decay is a real improvement;
- time-decayed minus market: +0.065 [0.045, 0.085], so the market is still clearly better.

![Calibration of baseline, time-decayed model and market on the test set](results/plots/baseline_vs_improved_calibration.png)

The model's errors grow over the test window. In 2024-25 the gap to the market is largest: log loss 1.121 (no decay), 1.071 (540-day), 0.967 (market) (`results/test_log_loss_by_season.csv`).

![Test log loss by season](results/plots/test_log_loss_by_season.png)

### Half-life selection

![Validation and test log loss across half-lives](results/plots/half_life_sensitivity.png)

Validation log loss has an interior minimum at 540 days (1.0163, vs 1.0278 with no decay). The right panel scores every half-life on the test set as a diagnostic only, not for selection: there the shortest half-life tried (180 days) is best, at 0.9881 (`results/half_life_sensitivity.csv`). So the validation split under-rewards short half-lives. My best guess at the reason: the tuning-train data ends in August 2021, right after the 2020-21 season played mostly without crowds, when home teams scored almost no more than away teams (log home/away goal ratio 0.008, vs 0.211 to 0.300 in 2014-15 to 2019-20, `results/home_advantage_by_season.csv`). A short half-life weights that season heavily and underestimates home advantage when crowds come back.

### Backtest

![Cumulative profit, 2% edge threshold](results/plots/baseline_vs_improved_cumulative_profit.png)

ROI is negative at every threshold from 0% to 10% for both models (`results/baseline_vs_improved_threshold_backtest.csv`). The no-decay model's bets at a 2% threshold have a model-estimated average EV of +51% against a realized ROI of -20.1% (`results/baseline_vs_improved_backtest.csv`): its biggest disagreements with the market are mostly its own mistakes.

## What I learned

- A strong benchmark changes the question. On its own, 52% accuracy looks fine. Next to the closing market (58.3%, and lower log loss) it is clearly behind.
- Check the edge of your search grid. The previous version of this repo picked a 1,095-day half-life, the largest value in its grid, and reported a test log loss of 1.0124 on 836 matches. Widening the grid exposed two problems. First, the train/test split put matches from the same day on both sides, so I now cut on a date boundary. Second, after that change the tuning split ended with Brentford seen in a single match (a clean sheet). With no prior, its defense estimate ran away, and the validation curve then favored no decay. A weak prior on team parameters fixed this. The validation minimum is now interior (540 days).
- Model selection on one validation window is fragile. A regime change (the empty-stadium season) can push the choice away from what works later.
- Disagreeing with the market is not the same as having an edge. The largest model-vs-market gaps lost the most.

## Next steps

- Rolling refit before each matchday, instead of one fit for two seasons.
- Better priors for promoted teams: Luton and Ipswich are absent from the training data, so they get league-average strength in 76 test matches (`results/split_context.csv`).
- Rolling-origin (multi-window) validation for the half-life, or a separate decay for home advantage.
- Dixon-Coles low-score correction, then closing-line-value analysis and Kelly vs flat staking.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # pinned; results were produced with Python 3.11.5
PYTHONPATH=src python src/run_pipeline.py     # add --download if data/raw is empty
PYTHONPATH=src python scripts/half_life_sensitivity.py   # sensitivity, bootstrap, per-season figures
python -m pytest -q                           # unit tests
```

`run_pipeline.py` writes predictions, metric tables and plots to `results/`. `--skip-improved-model` runs only the no-decay baseline.

## Repo layout

- `src/epl_model/`: data loading, model, time decay, evaluation, backtest, plotting
- `src/run_pipeline.py`: end-to-end runner
- `scripts/half_life_sensitivity.py`: diagnostics not used for model selection
- `tests/`: pytest suite (no-vig normalization, Poisson grid, split leakage, decay weights, backtest arithmetic)
- `notebooks/`: 01 workflow, 02 model explainer, 03 baseline diagnostics, 04 time-decay results
- `docs/project_writeup.md`: longer write-up

## Limitations

No lineups, injuries, or transfers; 1X2 only; no in-play component; a single fit for the whole two-season test window; independent Poisson goals with no low-score correction. This is a forecasting and evaluation exercise, not evidence of a profitable betting strategy.
