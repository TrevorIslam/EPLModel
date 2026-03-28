from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import calibration_table, multiclass_accuracy, multiclass_brier_score, multiclass_log_loss


OUTCOME_CODE_ORDER = np.array(["H", "D", "A"])
OUTCOME_NAME_ORDER = ["home", "draw", "away"]


def evaluate_sources(matches: pd.DataFrame, sources: dict[str, str]) -> pd.DataFrame:
    rows = []
    for label, prefix in sources.items():
        rows.append(
            {
                "source": label,
                "log_loss": multiclass_log_loss(matches, prefix),
                "brier_score": multiclass_brier_score(matches, prefix),
                "accuracy": multiclass_accuracy(matches, prefix),
                "matches": int(len(matches)),
            }
        )
    return pd.DataFrame(rows)


def probability_disagreement_summary(
    matches: pd.DataFrame,
    model_prefix: str = "model",
    market_prefix: str = "market",
) -> pd.DataFrame:
    rows = []
    for outcome in OUTCOME_NAME_ORDER:
        diff = matches[f"{model_prefix}_{outcome}_prob"] - matches[f"{market_prefix}_{outcome}_prob"]
        rows.append(
            {
                "outcome": outcome,
                "mean_diff": float(diff.mean()),
                "median_diff": float(diff.median()),
                "std_diff": float(diff.std()),
                "p10_diff": float(diff.quantile(0.10)),
                "p90_diff": float(diff.quantile(0.90)),
                "mean_abs_diff": float(diff.abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def prepare_analysis_frame(
    matches: pd.DataFrame,
    model_prefix: str = "model",
    market_prefix: str = "market",
) -> pd.DataFrame:
    df = matches.copy()

    market_probs = df[[f"{market_prefix}_home_prob", f"{market_prefix}_draw_prob", f"{market_prefix}_away_prob"]].to_numpy()
    favorite_idx = market_probs.argmax(axis=1)
    df["market_favorite_code"] = OUTCOME_CODE_ORDER[favorite_idx]
    df["market_favorite_prob"] = market_probs.max(axis=1)
    df["favorite_bucket"] = pd.cut(
        df["market_favorite_prob"],
        bins=[0.0, 0.45, 0.60, 1.0],
        labels=["balanced", "moderate_favorite", "strong_favorite"],
        include_lowest=True,
    )
    df["favorite_side"] = np.where(
        df["market_favorite_code"] == "H",
        "home_favorite",
        np.where(df["market_favorite_code"] == "A", "away_favorite", "draw_favorite"),
    )

    df["model_total_xg"] = df[f"{model_prefix}_home_xg"] + df[f"{model_prefix}_away_xg"]
    df["total_xg_bucket"] = pd.qcut(
        df["model_total_xg"],
        q=2,
        labels=["low_total_proxy", "high_total_proxy"],
        duplicates="drop",
    )

    match_number = df.groupby("season").cumcount() + 1
    matches_per_season = df.groupby("season")["season"].transform("size")
    season_progress = match_number / matches_per_season
    df["season_phase"] = np.where(
        season_progress <= (1 / 3),
        "early",
        np.where(season_progress >= (2 / 3), "late", "mid"),
    )

    disagreement = (
        df[[f"{model_prefix}_home_prob", f"{model_prefix}_draw_prob", f"{model_prefix}_away_prob"]].to_numpy()
        - df[[f"{market_prefix}_home_prob", f"{market_prefix}_draw_prob", f"{market_prefix}_away_prob"]].to_numpy()
    )
    df["max_abs_disagreement"] = np.abs(disagreement).max(axis=1)
    df["disagreement_bucket"] = pd.qcut(
        df["max_abs_disagreement"],
        q=3,
        labels=["small_disagreement", "medium_disagreement", "large_disagreement"],
        duplicates="drop",
    )
    return df


def slice_metrics(
    matches: pd.DataFrame,
    group_col: str,
    sources: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for group_name, group in matches.groupby(group_col, observed=False):
        for label, prefix in sources.items():
            rows.append(
                {
                    "slice": str(group_name),
                    "source": label,
                    "matches": int(len(group)),
                    "log_loss": multiclass_log_loss(group, prefix),
                    "brier_score": multiclass_brier_score(group, prefix),
                    "accuracy": multiclass_accuracy(group, prefix),
                }
            )
    return pd.DataFrame(rows)


def calibration_comparison(
    matches: pd.DataFrame,
    sources: dict[str, str],
    bins: int = 10,
) -> pd.DataFrame:
    frames = []
    for label, prefix in sources.items():
        for outcome in ["H", "D", "A"]:
            frame = calibration_table(matches, prefix=prefix, outcome=outcome, bins=bins).copy()
            frame["source"] = label
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)
