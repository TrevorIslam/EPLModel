from __future__ import annotations

import pandas as pd


OUTCOME_TO_PROB_COLUMN = {
    "H": ("home_prob", "home_odds"),
    "D": ("draw_prob", "draw_odds"),
    "A": ("away_prob", "away_odds"),
}


def run_value_backtest(
    matches: pd.DataFrame,
    edge_threshold: float = 0.02,
    model_prefix: str = "model",
    market_prefix: str = "market",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bets: list[dict[str, float | str]] = []

    for row in matches.itertuples(index=False):
        outcome_rows = []
        for outcome, (prob_suffix, odds_col) in OUTCOME_TO_PROB_COLUMN.items():
            model_prob = getattr(row, f"{model_prefix}_{prob_suffix}")
            market_prob = getattr(row, f"{market_prefix}_{prob_suffix}")
            odds = getattr(row, odds_col)
            prob_edge = model_prob - market_prob
            model_ev = (model_prob * odds) - 1.0

            outcome_rows.append(
                {
                    "outcome": outcome,
                    "model_prob": model_prob,
                    "market_prob": market_prob,
                    "prob_edge": prob_edge,
                    "model_ev": model_ev,
                    "odds": odds,
                }
            )

        best_bet = max(outcome_rows, key=lambda item: item["prob_edge"])
        if best_bet["prob_edge"] < edge_threshold:
            continue

        won = row.result == best_bet["outcome"]
        profit = best_bet["odds"] - 1.0 if won else -1.0
        bets.append(
            {
                "date": row.date,
                "season": row.season,
                "home_team": row.home_team,
                "away_team": row.away_team,
                "bet_outcome": best_bet["outcome"],
                "actual_result": row.result,
                "book_odds": best_bet["odds"],
                "model_prob": best_bet["model_prob"],
                "market_prob": best_bet["market_prob"],
                "prob_edge": best_bet["prob_edge"],
                "model_ev": best_bet["model_ev"],
                "won": won,
                "profit": profit,
            }
        )

    bets_df = pd.DataFrame(bets)
    if bets_df.empty:
        summary = pd.DataFrame(
            [
                {
                    "bets": 0,
                    "turnover": 0.0,
                    "profit": 0.0,
                    "roi": 0.0,
                    "hit_rate": 0.0,
                    "avg_prob_edge": 0.0,
                    "avg_model_ev": 0.0,
                }
            ]
        )
        return bets_df, summary

    bets_df["cumulative_profit"] = bets_df["profit"].cumsum()

    summary = pd.DataFrame(
        [
            {
                "bets": int(len(bets_df)),
                "turnover": float(len(bets_df)),
                "profit": float(bets_df["profit"].sum()),
                "roi": float(bets_df["profit"].mean()),
                "hit_rate": float(bets_df["won"].mean()),
                "avg_prob_edge": float(bets_df["prob_edge"].mean()),
                "avg_model_ev": float(bets_df["model_ev"].mean()),
            }
        ]
    )
    return bets_df, summary


def threshold_backtest_grid(
    matches: pd.DataFrame,
    thresholds: list[float],
    model_prefix: str = "model",
    market_prefix: str = "market",
    source_name: str | None = None,
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        _, summary = run_value_backtest(
            matches,
            edge_threshold=threshold,
            model_prefix=model_prefix,
            market_prefix=market_prefix,
        )
        row = summary.iloc[0].to_dict()
        row["edge_threshold"] = threshold
        if source_name is not None:
            row["source"] = source_name
        rows.append(row)
    return pd.DataFrame(rows)
