from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluation import multiclass_brier_score, multiclass_log_loss
from .model import PoissonMatchModel, fit_weighted_poisson_model, predict_matches


# Half-lives (in days) tried on the validation split. ``inf`` means no decay,
# i.e. every training match gets weight 1 (identical to the baseline fit).
DEFAULT_CANDIDATE_HALF_LIVES = [180.0, 365.0, 540.0, 730.0, 1095.0, 1460.0, 1825.0, 2555.0, 3650.0, float("inf")]


@dataclass
class TimeDecaySelectionResult:
    best_half_life_days: float
    validation_results: pd.DataFrame


def date_boundary_split_index(matches: pd.DataFrame, train_fraction: float) -> int:
    """Index that puts roughly ``train_fraction`` of the (date-sorted) matches first.

    The cut is moved back to the start of a match date, so no calendar day
    appears on both sides of the split (a same-day result in the training
    set would otherwise leak into the evaluation set).
    """
    dates = pd.to_datetime(matches["date"]).reset_index(drop=True)
    if not dates.is_monotonic_increasing:
        raise ValueError("matches must be sorted by date before splitting.")
    split_idx = int(len(matches) * train_fraction)
    split_idx = min(max(split_idx, 1), len(matches) - 1)
    while split_idx > 1 and dates.iloc[split_idx] == dates.iloc[split_idx - 1]:
        split_idx -= 1
    return split_idx


def _chronological_split(matches: pd.DataFrame, validation_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = date_boundary_split_index(matches, 1 - validation_fraction)
    return matches.iloc[:split_idx].copy(), matches.iloc[split_idx:].copy()


def compute_time_decay_weights(
    matches: pd.DataFrame,
    half_life_days: float,
    reference_date: pd.Timestamp | None = None,
) -> pd.Series:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive.")

    if np.isinf(half_life_days):
        return pd.Series(np.ones(len(matches)), index=matches.index, name="time_weight")

    reference_date = reference_date or matches["date"].max()
    ages = (reference_date - pd.to_datetime(matches["date"])).dt.days.astype(float)
    decay_rate = np.log(2.0) / half_life_days
    weights = np.exp(-decay_rate * ages)
    return pd.Series(weights, index=matches.index, name="time_weight")


def fit_time_weighted_poisson_model(
    matches: pd.DataFrame,
    half_life_days: float,
    reference_date: pd.Timestamp | None = None,
) -> PoissonMatchModel:
    weights = compute_time_decay_weights(matches, half_life_days=half_life_days, reference_date=reference_date)
    return fit_weighted_poisson_model(matches, weights=weights)


def select_time_decay_half_life(
    matches: pd.DataFrame,
    candidate_half_lives: list[float] | None = None,
    validation_fraction: float = 0.20,
    max_goals: int = 10,
) -> TimeDecaySelectionResult:
    candidate_half_lives = candidate_half_lives or DEFAULT_CANDIDATE_HALF_LIVES
    tuning_train, tuning_validation = _chronological_split(matches, validation_fraction=validation_fraction)

    rows = []
    for half_life_days in candidate_half_lives:
        model = fit_time_weighted_poisson_model(
            tuning_train,
            half_life_days=half_life_days,
            reference_date=tuning_train["date"].max(),
        )
        validation_predictions = predict_matches(model, tuning_validation, prefix="candidate", max_goals=max_goals)
        rows.append(
            {
                "half_life_days": half_life_days,
                "validation_matches": int(len(tuning_validation)),
                "validation_log_loss": multiclass_log_loss(validation_predictions, "candidate"),
                "validation_brier_score": multiclass_brier_score(validation_predictions, "candidate"),
            }
        )

    validation_results = pd.DataFrame(rows).sort_values(
        ["validation_log_loss", "validation_brier_score", "half_life_days"]
    ).reset_index(drop=True)
    best_half_life_days = float(validation_results.iloc[0]["half_life_days"])
    return TimeDecaySelectionResult(
        best_half_life_days=best_half_life_days,
        validation_results=validation_results,
    )
