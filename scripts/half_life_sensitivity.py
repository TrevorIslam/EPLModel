"""Diagnostic: how does the time-decay half-life affect validation AND test loss?

The pipeline picks the half-life on a validation split inside the training
data (results/model_selection.csv). This script additionally scores every
candidate half-life on the held-out test set. The test column is a diagnostic
only: choosing the half-life from it would leak test information.

It also runs a paired bootstrap over test matches for the log-loss gap
between each source and the no-vig market.

Run from the repo root after src/run_pipeline.py:
    PYTHONPATH=src python scripts/half_life_sensitivity.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from epl_model.data import DEFAULT_SEASONS, load_match_data
from epl_model.evaluation import add_market_probabilities, add_match_results, multiclass_brier_score, multiclass_log_loss
from epl_model.improved_model import DEFAULT_CANDIDATE_HALF_LIVES, _chronological_split, fit_time_weighted_poisson_model
from epl_model.model import predict_matches
from epl_model.pipeline import chronological_train_test_split

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
PLOTS = RESULTS / "plots"
MAP = {"H": 0, "D": 1, "A": 2}


def per_match_log_loss(df: pd.DataFrame, prefix: str) -> np.ndarray:
    probs = df[[f"{prefix}_home_prob", f"{prefix}_draw_prob", f"{prefix}_away_prob"]].to_numpy()
    idx = df["result"].map(MAP).to_numpy()
    return -np.log(np.clip(probs[np.arange(len(df)), idx], 1e-12, 1.0))


def main() -> None:
    matches = add_market_probabilities(add_match_results(load_match_data(REPO / "data" / "raw", DEFAULT_SEASONS)))
    train, test = chronological_train_test_split(matches, test_fraction=0.20)

    # Context for the selection result: what the tuning split looks like, how
    # many evaluation matches involve a team the fit has never seen (those
    # teams get average attack/defense), and per-season home advantage.
    tune_train, tune_val = _chronological_split(train, validation_fraction=0.20)
    context = []
    for name, fit_set, eval_set in [("validation", tune_train, tune_val), ("test", train, test)]:
        seen = set(fit_set["home_team"]) | set(fit_set["away_team"])
        unseen = ~(eval_set["home_team"].isin(seen) & eval_set["away_team"].isin(seen))
        context.append(
            {
                "split": name,
                "fit_last_date": fit_set["date"].max().date(),
                "eval_first_date": eval_set["date"].min().date(),
                "eval_last_date": eval_set["date"].max().date(),
                "eval_matches": len(eval_set),
                "eval_matches_with_unseen_team": int(unseen.sum()),
                "unseen_teams": " ".join(sorted((set(eval_set["home_team"]) | set(eval_set["away_team"])) - seen)),
            }
        )
    pd.DataFrame(context).to_csv(RESULTS / "split_context.csv", index=False)
    print(pd.DataFrame(context).to_string(index=False))
    season_goals = matches.groupby("season")[["home_goals", "away_goals"]].mean()
    season_goals["log_home_away_goal_ratio"] = np.log(season_goals["home_goals"] / season_goals["away_goals"])
    season_goals.to_csv(RESULTS / "home_advantage_by_season.csv")
    print(season_goals.round(3).to_string())

    selection = pd.read_csv(RESULTS / "model_selection.csv")
    selected = float(selection["selected_half_life_days"].iloc[0])
    rows = []
    test_scored = test.copy()
    for hl in DEFAULT_CANDIDATE_HALF_LIVES:
        model = fit_time_weighted_poisson_model(train, half_life_days=hl, reference_date=train["date"].max())
        pred = predict_matches(model, test, prefix="cand")
        val = selection.loc[np.isclose(selection["half_life_days"], hl) | (np.isinf(hl) & np.isinf(selection["half_life_days"]))]
        rows.append(
            {
                "half_life_days": hl,
                "validation_log_loss": float(val["validation_log_loss"].iloc[0]),
                "test_log_loss": multiclass_log_loss(pred, "cand"),
                "test_brier_score": multiclass_brier_score(pred, "cand"),
                "test_matches": len(pred),
            }
        )
        if hl == selected or np.isinf(hl):
            key = "nodecay" if np.isinf(hl) else "selected"
            for o in ["home", "draw", "away"]:
                test_scored[f"{key}_{o}_prob"] = pred[f"cand_{o}_prob"].to_numpy()
    sens = pd.DataFrame(rows)
    sens.to_csv(RESULTS / "half_life_sensitivity.csv", index=False)
    print(sens.to_string(index=False))

    # Paired bootstrap of mean log-loss differences on the test set.
    rng = np.random.default_rng(0)
    n = len(test_scored)
    ll = {k: per_match_log_loss(test_scored, k) for k in ["nodecay", "selected", "market"]}
    boot_idx = rng.integers(0, n, size=(5000, n))
    brows = []
    for a, b in [("nodecay", "market"), ("selected", "market"), ("selected", "nodecay")]:
        d = ll[a] - ll[b]
        samples = d[boot_idx].mean(axis=1)
        brows.append(
            {
                "comparison": f"{a} minus {b}",
                "mean_log_loss_diff": float(d.mean()),
                "ci95_low": float(np.percentile(samples, 2.5)),
                "ci95_high": float(np.percentile(samples, 97.5)),
                "bootstrap_samples": 5000,
                "matches": n,
            }
        )
    boot = pd.DataFrame(brows)
    boot.to_csv(RESULTS / "log_loss_bootstrap.csv", index=False)
    print(boot.to_string(index=False))

    # Plot: validation vs test log loss across half-lives.
    finite = sens[np.isfinite(sens["half_life_days"])]
    nodecay = sens[np.isinf(sens["half_life_days"])].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [
        (axes[0], "validation_log_loss", "Validation (used for selection)"),
        (axes[1], "test_log_loss", "Test (diagnostic only)"),
    ]:
        ax.plot(finite["half_life_days"], finite[col], marker="o", label="time-decayed")
        ax.axhline(nodecay[col], color="gray", linestyle="--", label="no decay")
        ax.set_xlabel("Half-life (days)")
        ax.set_ylabel("Log loss")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "half_life_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot: test log loss by season.
    test_scored["ll_nodecay"] = ll["nodecay"]
    test_scored["ll_selected"] = ll["selected"]
    test_scored["ll_market"] = ll["market"]
    by_season = test_scored.groupby("season")[["ll_nodecay", "ll_selected", "ll_market"]].mean()
    by_season["matches"] = test_scored.groupby("season").size()
    by_season.to_csv(RESULTS / "test_log_loss_by_season.csv")
    print(by_season.to_string())
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(by_season))
    for i, (col, label) in enumerate(
        [("ll_nodecay", "Poisson, no decay (baseline)"), ("ll_selected", f"Poisson, {selected:.0f}-day half-life (selected)"), ("ll_market", "No-vig market")]
    ):
        ax.bar(x + (i - 1) * 0.27, by_season[col], width=0.27, label=label)
    ax.set_xticks(x, [f"{s}\n(n={m})" for s, m in zip(by_season.index, by_season["matches"])])
    ax.set_ylabel("Test log loss")
    ax.set_ylim(0.8, by_season[["ll_nodecay", "ll_selected", "ll_market"]].to_numpy().max() + 0.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "test_log_loss_by_season.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
