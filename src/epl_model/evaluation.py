from __future__ import annotations

import numpy as np
import pandas as pd


OUTCOME_ORDER = ["H", "D", "A"]
OUTCOME_LABELS = {"H": "home", "D": "draw", "A": "away"}


def add_match_results(matches: pd.DataFrame) -> pd.DataFrame:
    result = matches.copy()
    result["result"] = np.where(
        result["home_goals"] > result["away_goals"],
        "H",
        np.where(result["home_goals"] < result["away_goals"], "A", "D"),
    )
    return result


def add_market_probabilities(matches: pd.DataFrame) -> pd.DataFrame:
    result = matches.copy()
    implied = pd.DataFrame(
        {
            "home": 1.0 / result["home_odds"],
            "draw": 1.0 / result["draw_odds"],
            "away": 1.0 / result["away_odds"],
        }
    )
    overround = implied.sum(axis=1)

    result["market_home_prob"] = implied["home"] / overround
    result["market_draw_prob"] = implied["draw"] / overround
    result["market_away_prob"] = implied["away"] / overround
    result["market_overround"] = overround
    return result


def _one_hot_results(results: pd.Series) -> np.ndarray:
    mapping = {"H": 0, "D": 1, "A": 2}
    encoded = np.zeros((len(results), 3))
    encoded[np.arange(len(results)), results.map(mapping).to_numpy()] = 1.0
    return encoded


def _probability_frame(matches: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [f"{prefix}_home_prob", f"{prefix}_draw_prob", f"{prefix}_away_prob"]
    return matches[cols].to_numpy()


def multiclass_log_loss(matches: pd.DataFrame, prefix: str, eps: float = 1e-12) -> float:
    probs = np.clip(_probability_frame(matches, prefix), eps, 1 - eps)
    mapping = {"H": 0, "D": 1, "A": 2}
    indices = matches["result"].map(mapping).to_numpy()
    chosen = probs[np.arange(len(matches)), indices]
    return float(-np.mean(np.log(chosen)))


def multiclass_brier_score(matches: pd.DataFrame, prefix: str) -> float:
    actual = _one_hot_results(matches["result"])
    probs = _probability_frame(matches, prefix)
    return float(np.mean(np.sum((probs - actual) ** 2, axis=1)))


def multiclass_accuracy(matches: pd.DataFrame, prefix: str) -> float:
    probs = _probability_frame(matches, prefix)
    predicted = np.array(OUTCOME_ORDER)[np.argmax(probs, axis=1)]
    return float(np.mean(predicted == matches["result"].to_numpy()))


def evaluate_predictions(matches: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
    rows = []
    for prefix in prefixes:
        rows.append(
            {
                "source": prefix,
                "log_loss": multiclass_log_loss(matches, prefix),
                "brier_score": multiclass_brier_score(matches, prefix),
                "accuracy": multiclass_accuracy(matches, prefix),
            }
        )
    return pd.DataFrame(rows)


def calibration_table(
    matches: pd.DataFrame,
    prefix: str,
    outcome: str,
    bins: int = 10,
) -> pd.DataFrame:
    outcome_name = OUTCOME_LABELS[outcome]
    prob_col = f"{prefix}_{outcome_name}_prob"
    calibration_df = matches[[prob_col, "result"]].copy()
    calibration_df["actual"] = (calibration_df["result"] == outcome).astype(float)

    unique_probs = calibration_df[prob_col].nunique()
    if unique_probs < 2:
        return pd.DataFrame(
            {
                "bin": ["all"],
                "mean_predicted_prob": [calibration_df[prob_col].mean()],
                "observed_frequency": [calibration_df["actual"].mean()],
                "count": [len(calibration_df)],
                "source": [prefix],
                "outcome": [outcome],
            }
        )

    n_bins = min(bins, unique_probs)
    calibration_df["bin"] = pd.qcut(calibration_df[prob_col], q=n_bins, duplicates="drop")
    grouped = calibration_df.groupby("bin", observed=False)

    return (
        grouped.agg(
            mean_predicted_prob=(prob_col, "mean"),
            observed_frequency=("actual", "mean"),
            count=("actual", "size"),
        )
        .reset_index()
        .assign(source=prefix, outcome=outcome)
    )
