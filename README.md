# EPL Market Pricing Model

Research project on pre-match English Premier League 1X2 pricing. The aim is to estimate fair home/draw/away probabilities from historical results, compare them with bookmaker closing odds after removing vig, and study where a transparent statistical model does and does not keep up with the market.

## Project goal

- Estimate fair EPL 1X2 probabilities from historical match data.
- Benchmark those probabilities against the no-vig closing market.
- Treat the problem as probabilistic forecasting and market comparison, not as a search for a flashy betting system.

## Data and models

- League: English Premier League
- Seasons: 2014-15 through 2024-25
- Data source: [Football-Data.co.uk](https://www.football-data.co.uk/)
- Market: 1X2 only

Models in the repo:

- Baseline: Poisson attack/defense model with home advantage
- Improved: time-decayed Poisson model with the same structure, but less weight on older matches

## Evaluation

The project uses a chronological train/test split and evaluates:

- log loss
- Brier score
- calibration
- comparison with no-vig bookmaker probabilities
- a simple one-bet-per-match backtest based on model-minus-market probability edge

## Key findings

Held-out test set:

- Baseline log loss: `1.0365`
- Improved log loss: `1.0124`
- Market log loss: `0.9325`
- Baseline Brier: `0.6185`
- Improved Brier: `0.6037`
- Market Brier: `0.5503`

The closing market remains clearly stronger than either model. The baseline analysis shows that the model degrades as the test window moves farther from the training sample, especially in the latest season. That points more strongly to stale team strengths than to a pure low-score-correlation issue, which is why the first improvement is time decay rather than a Dixon-Coles adjustment.

The time-decayed model helps modestly. It improves log loss, Brier score, accuracy, and the simple backtest, but it does not beat the market. That is a useful result rather than a disappointing one: the project is strongest as a disciplined market-benchmark exercise.

## Repo structure

- `src/epl_model/`: data loading, models, evaluation, backtesting, plotting, and research helpers
- `src/run_pipeline.py`: end-to-end runner
- `data/raw/`: Football-Data CSVs
- `data/processed/`: cleaned match data
- `notebooks/`: workflow, model walkthrough, baseline diagnostics, and improved-model results
- `results/`: predictions, summary tables, and plots
- `docs/project_writeup.md`: compact technical write-up

## Running the project

Set up the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the full pipeline with local data:

```bash
PYTHONPATH=src python3 src/run_pipeline.py
```

If the raw CSVs are missing, allow the runner to download them:

```bash
PYTHONPATH=src python3 src/run_pipeline.py --download
```

To skip the improved-model comparison and run only the baseline outputs:

```bash
PYTHONPATH=src python3 src/run_pipeline.py --skip-improved-model
```

## Notebooks

- [01_end_to_end_workflow.ipynb](/Users/trevorislam/Documents/EPLModel/notebooks/01_end_to_end_workflow.ipynb): pipeline walkthrough
- [02_model_explainer.ipynb](/Users/trevorislam/Documents/EPLModel/notebooks/02_model_explainer.ipynb): background on the baseline model and metrics
- [03_model_analysis.ipynb](/Users/trevorislam/Documents/EPLModel/notebooks/03_model_analysis.ipynb): baseline diagnostics against the market
- [04_improved_model_results.ipynb](/Users/trevorislam/Documents/EPLModel/notebooks/04_improved_model_results.ipynb): time-decayed model results

## Core outputs

- `results/test_predictions.csv`
- `results/evaluation_summary.csv`
- `results/backtest_summary.csv`
- `results/comparison_test_predictions.csv`
- `results/baseline_vs_improved_evaluation.csv`
- `results/baseline_vs_improved_backtest.csv`
- `results/baseline_vs_improved_threshold_backtest.csv`
- `results/model_selection.csv`

## Limitations

- No player, injury, or lineup information
- No live or in-play component
- No total-goals or Asian handicap markets
- No explicit low-score dependence adjustment in the current improved model
- No rolling re-estimation before each match date

The project is most useful as a clean, transparent research baseline for football pricing rather than as evidence of a profitable betting strategy.
