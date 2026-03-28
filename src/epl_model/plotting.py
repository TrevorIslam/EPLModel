from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "epl_model_mpl"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation import OUTCOME_LABELS, calibration_table


def save_calibration_plot(matches: pd.DataFrame, prefix: str, out_path: str | Path, bins: int = 10) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True, sharey=True)

    for ax, outcome in zip(axes, ["H", "D", "A"], strict=True):
        curve = calibration_table(matches, prefix=prefix, outcome=outcome, bins=bins)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.plot(curve["mean_predicted_prob"], curve["observed_frequency"], marker="o")
        ax.set_title(f"{prefix.title()} {OUTCOME_LABELS[outcome].title()}")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_multi_source_calibration_plot(
    matches: pd.DataFrame,
    source_map: dict[str, str],
    out_path: str | Path,
    bins: int = 10,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True, sharey=True)

    for ax, outcome in zip(axes, ["H", "D", "A"], strict=True):
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        for label, prefix in source_map.items():
            curve = calibration_table(matches, prefix=prefix, outcome=outcome, bins=bins)
            ax.plot(curve["mean_predicted_prob"], curve["observed_frequency"], marker="o", label=label)
        ax.set_title(f"{OUTCOME_LABELS[outcome].title()} Calibration")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_market_scatter(matches: pd.DataFrame, out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = {"home": "#1f77b4", "draw": "#ff7f0e", "away": "#2ca02c"}

    for outcome, color in colors.items():
        ax.scatter(
            matches[f"market_{outcome}_prob"],
            matches[f"model_{outcome}_prob"],
            alpha=0.4,
            s=16,
            label=outcome.title(),
            color=color,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Market implied probability (no vig)")
    ax.set_ylabel("Model probability")
    ax.set_title("Model vs Market")
    ax.legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_comparison_plot(metrics: pd.DataFrame, out_path: str | Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metric_names = ["log_loss", "brier_score", "accuracy"]

    for ax, metric_name in zip(axes, metric_names, strict=True):
        ax.bar(metrics["source"], metrics[metric_name], color=["#1f77b4", "#2ca02c", "#ff7f0e"][: len(metrics)])
        ax.set_title(metric_name.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cumulative_profit_plot(bets: pd.DataFrame, out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))

    if bets.empty:
        ax.text(0.5, 0.5, "No bets passed the threshold.", ha="center", va="center")
        ax.set_axis_off()
    else:
        x = np.arange(1, len(bets) + 1)
        ax.plot(x, bets["cumulative_profit"], linewidth=2)
        ax.axhline(0, linestyle="--", color="gray", linewidth=1)
        ax.set_xlabel("Bet number")
        ax.set_ylabel("Cumulative profit")
        ax.set_title("Backtest Cumulative Profit")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_multi_cumulative_profit_plot(bets_map: dict[str, pd.DataFrame], out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))

    plotted = False
    for label, bets in bets_map.items():
        if bets.empty:
            continue
        x = np.arange(1, len(bets) + 1)
        ax.plot(x, bets["cumulative_profit"], linewidth=2, label=label)
        plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "No bets passed the threshold.", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.axhline(0, linestyle="--", color="gray", linewidth=1)
        ax.set_xlabel("Bet number")
        ax.set_ylabel("Cumulative profit")
        ax.set_title("Cumulative Profit Comparison")
        ax.legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
