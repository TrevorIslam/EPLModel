from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import run_value_backtest, threshold_backtest_grid
from .data import DEFAULT_SEASONS, download_football_data_csvs, load_match_data
from .evaluation import add_market_probabilities, add_match_results, calibration_table, evaluate_predictions
from .improved_model import fit_time_weighted_poisson_model, select_time_decay_half_life
from .model import fit_poisson_model, predict_matches
from .plotting import (
    save_calibration_plot,
    save_cumulative_profit_plot,
    save_evaluation_comparison_plot,
    save_model_market_scatter,
    save_multi_cumulative_profit_plot,
    save_multi_source_calibration_plot,
)
from .research import calibration_comparison, evaluate_sources


def chronological_train_test_split(matches: pd.DataFrame, test_fraction: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if len(matches) < 2:
        raise ValueError("Need at least two matches to create a chronological split.")

    split_idx = int(len(matches) * (1 - test_fraction))
    split_idx = min(max(split_idx, 1), len(matches) - 1)
    return matches.iloc[:split_idx].copy(), matches.iloc[split_idx:].copy()


def run_pipeline(
    data_dir: str | Path = "data/raw",
    results_dir: str | Path = "results",
    seasons: list[str] | None = None,
    test_fraction: float = 0.20,
    edge_threshold: float = 0.02,
    max_goals: int = 10,
    download_missing: bool = False,
    run_improved_model: bool = True,
    decay_candidate_half_lives: list[float] | None = None,
) -> dict[str, Any]:
    seasons = seasons or DEFAULT_SEASONS
    data_path = Path(data_dir)
    results_path = Path(results_dir)
    plots_path = results_path / "plots"
    processed_path = data_path.parent / "processed"

    if download_missing:
        download_football_data_csvs(seasons=seasons, out_dir=data_path)

    matches = load_match_data(data_dir=data_path, seasons=seasons)
    matches = add_match_results(matches)
    matches = add_market_probabilities(matches)

    processed_path.mkdir(parents=True, exist_ok=True)
    matches.to_csv(processed_path / "epl_matches_standardized.csv", index=False)

    train_matches, test_matches = chronological_train_test_split(matches, test_fraction=test_fraction)
    model = fit_poisson_model(train_matches)
    train_predictions = predict_matches(model, train_matches, prefix="model", max_goals=max_goals)
    test_predictions = predict_matches(model, test_matches, prefix="model", max_goals=max_goals)

    evaluation = evaluate_predictions(test_predictions, prefixes=["model", "market"])

    calibration_frames = []
    for prefix in ["model", "market"]:
        for outcome in ["H", "D", "A"]:
            calibration_frames.append(calibration_table(test_predictions, prefix=prefix, outcome=outcome))
    calibration = pd.concat(calibration_frames, ignore_index=True)

    bets, backtest_summary = run_value_backtest(
        test_predictions,
        edge_threshold=edge_threshold,
        model_prefix="model",
        market_prefix="market",
    )

    results_path.mkdir(parents=True, exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)

    train_predictions.to_csv(results_path / "train_predictions.csv", index=False)
    test_predictions.to_csv(results_path / "test_predictions.csv", index=False)
    evaluation.to_csv(results_path / "evaluation_summary.csv", index=False)
    calibration.to_csv(results_path / "calibration_summary.csv", index=False)
    bets.to_csv(results_path / "backtest_bets.csv", index=False)
    backtest_summary.to_csv(results_path / "backtest_summary.csv", index=False)

    save_calibration_plot(test_predictions, prefix="model", out_path=plots_path / "model_calibration.png")
    save_calibration_plot(test_predictions, prefix="market", out_path=plots_path / "market_calibration.png")
    save_model_market_scatter(test_predictions, out_path=plots_path / "model_vs_market.png")
    save_cumulative_profit_plot(bets, out_path=plots_path / "cumulative_profit.png")

    outputs: dict[str, Any] = {
        "matches": matches,
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "evaluation": evaluation,
        "calibration": calibration,
        "bets": bets,
        "backtest_summary": backtest_summary,
        "model": model,
    }

    if not run_improved_model:
        return outputs

    selection_result = select_time_decay_half_life(
        train_matches,
        candidate_half_lives=decay_candidate_half_lives,
        max_goals=max_goals,
    )
    improved_model = fit_time_weighted_poisson_model(
        train_matches,
        half_life_days=selection_result.best_half_life_days,
        reference_date=train_matches["date"].max(),
    )
    improved_train_predictions = predict_matches(improved_model, train_predictions, prefix="improved", max_goals=max_goals)
    comparison_test_predictions = predict_matches(improved_model, test_predictions, prefix="improved", max_goals=max_goals)

    comparison_evaluation = evaluate_sources(
        comparison_test_predictions,
        sources={"baseline": "model", "improved": "improved", "market": "market"},
    )
    comparison_calibration = calibration_comparison(
        comparison_test_predictions,
        sources={"baseline": "model", "improved": "improved", "market": "market"},
    )

    baseline_bets, baseline_backtest = run_value_backtest(
        comparison_test_predictions,
        edge_threshold=edge_threshold,
        model_prefix="model",
        market_prefix="market",
    )
    improved_bets, improved_backtest = run_value_backtest(
        comparison_test_predictions,
        edge_threshold=edge_threshold,
        model_prefix="improved",
        market_prefix="market",
    )
    baseline_backtest["source"] = "baseline"
    improved_backtest["source"] = "improved"
    comparison_backtest = pd.concat([baseline_backtest, improved_backtest], ignore_index=True)

    threshold_grid = pd.concat(
        [
            threshold_backtest_grid(
                comparison_test_predictions,
                thresholds=[0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
                model_prefix="model",
                market_prefix="market",
                source_name="baseline",
            ),
            threshold_backtest_grid(
                comparison_test_predictions,
                thresholds=[0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
                model_prefix="improved",
                market_prefix="market",
                source_name="improved",
            ),
        ],
        ignore_index=True,
    )

    selection_df = selection_result.validation_results.copy()
    selection_df["selected_half_life_days"] = selection_result.best_half_life_days

    comparison_test_predictions.to_csv(results_path / "comparison_test_predictions.csv", index=False)
    improved_train_predictions.to_csv(results_path / "improved_train_predictions.csv", index=False)
    comparison_evaluation.to_csv(results_path / "baseline_vs_improved_evaluation.csv", index=False)
    comparison_calibration.to_csv(results_path / "baseline_vs_improved_calibration.csv", index=False)
    comparison_backtest.to_csv(results_path / "baseline_vs_improved_backtest.csv", index=False)
    threshold_grid.to_csv(results_path / "baseline_vs_improved_threshold_backtest.csv", index=False)
    baseline_bets.to_csv(results_path / "baseline_backtest_bets.csv", index=False)
    improved_bets.to_csv(results_path / "improved_backtest_bets.csv", index=False)
    selection_df.to_csv(results_path / "model_selection.csv", index=False)

    save_multi_source_calibration_plot(
        comparison_test_predictions,
        source_map={"Baseline": "model", "Improved": "improved", "Market": "market"},
        out_path=plots_path / "baseline_vs_improved_calibration.png",
    )
    save_multi_cumulative_profit_plot(
        {"Baseline": baseline_bets, "Improved": improved_bets},
        out_path=plots_path / "baseline_vs_improved_cumulative_profit.png",
    )
    save_evaluation_comparison_plot(
        comparison_evaluation,
        out_path=plots_path / "baseline_vs_improved_metrics.png",
    )

    outputs.update(
        {
            "improved_model": improved_model,
            "improved_train_predictions": improved_train_predictions,
            "comparison_test_predictions": comparison_test_predictions,
            "comparison_evaluation": comparison_evaluation,
            "comparison_calibration": comparison_calibration,
            "comparison_backtest": comparison_backtest,
            "baseline_bets": baseline_bets,
            "improved_bets": improved_bets,
            "threshold_backtest": threshold_grid,
            "model_selection": selection_df,
            "selection_result": selection_result,
        }
    )
    return outputs
