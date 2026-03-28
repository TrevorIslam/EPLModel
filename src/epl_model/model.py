from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


@dataclass
class PoissonMatchModel:
    teams: list[str]
    attack: pd.Series
    defense: pd.Series
    home_advantage: float

    def goal_rates(self, home_team: str, away_team: str) -> tuple[float, float]:
        home_attack = float(self.attack.get(home_team, 0.0))
        away_attack = float(self.attack.get(away_team, 0.0))
        home_defense = float(self.defense.get(home_team, 0.0))
        away_defense = float(self.defense.get(away_team, 0.0))

        home_lambda = np.exp(
            self.home_advantage + home_attack + away_defense
        )
        away_lambda = np.exp(away_attack + home_defense)
        return float(home_lambda), float(away_lambda)

    def predict_1x2(self, home_team: str, away_team: str, max_goals: int = 10) -> dict[str, float]:
        home_lambda, away_lambda = self.goal_rates(home_team, away_team)
        goal_grid = np.arange(max_goals + 1)

        home_pmf = poisson.pmf(goal_grid, home_lambda)
        away_pmf = poisson.pmf(goal_grid, away_lambda)
        score_matrix = np.outer(home_pmf, away_pmf)
        score_matrix = score_matrix / score_matrix.sum()

        return {
            "home_prob": float(np.tril(score_matrix, -1).sum()),
            "draw_prob": float(np.trace(score_matrix)),
            "away_prob": float(np.triu(score_matrix, 1).sum()),
            "home_xg": home_lambda,
            "away_xg": away_lambda,
        }


def fit_weighted_poisson_model(
    matches: pd.DataFrame,
    weights: np.ndarray | pd.Series | None = None,
) -> PoissonMatchModel:
    teams = sorted(set(matches["home_team"]).union(matches["away_team"]))
    team_to_idx = {team: idx for idx, team in enumerate(teams)}
    n_teams = len(teams)

    home_idx = matches["home_team"].map(team_to_idx).to_numpy()
    away_idx = matches["away_team"].map(team_to_idx).to_numpy()
    home_goals = matches["home_goals"].to_numpy()
    away_goals = matches["away_goals"].to_numpy()
    weights_array = np.ones(len(matches)) if weights is None else np.asarray(weights, dtype=float)
    if len(weights_array) != len(matches):
        raise ValueError("weights must have the same length as matches")

    def unpack_params(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        attack_free = params[: n_teams - 1]
        defense_free = params[n_teams - 1 : (2 * n_teams) - 2]
        home_advantage = params[-1]

        attack = np.append(attack_free, -attack_free.sum())
        defense = np.append(defense_free, -defense_free.sum())
        return attack, defense, home_advantage

    def neg_log_likelihood(params: np.ndarray) -> float:
        attack, defense, home_advantage = unpack_params(params)

        home_lambda = np.exp(home_advantage + attack[home_idx] + defense[away_idx])
        away_lambda = np.exp(attack[away_idx] + defense[home_idx])

        home_ll = home_goals * np.log(home_lambda) - home_lambda - gammaln(home_goals + 1)
        away_ll = away_goals * np.log(away_lambda) - away_lambda - gammaln(away_goals + 1)
        return float(-(weights_array * (home_ll + away_ll)).sum())

    init = np.zeros((2 * n_teams) - 1)
    init[-1] = np.log((home_goals.mean() + 1e-8) / (away_goals.mean() + 1e-8))

    result = minimize(
        neg_log_likelihood,
        init,
        method="L-BFGS-B",
        options={"maxiter": 2000, "maxfun": 20000},
    )
    if not result.success:
        raise RuntimeError(f"Poisson fit failed: {result.message}")

    attack, defense, home_advantage = unpack_params(result.x)
    return PoissonMatchModel(
        teams=teams,
        attack=pd.Series(attack, index=teams, name="attack"),
        defense=pd.Series(defense, index=teams, name="defense"),
        home_advantage=float(home_advantage),
    )


def fit_poisson_model(matches: pd.DataFrame) -> PoissonMatchModel:
    return fit_weighted_poisson_model(matches)


def predict_matches(
    model: PoissonMatchModel,
    matches: pd.DataFrame,
    prefix: str = "model",
    max_goals: int = 10,
) -> pd.DataFrame:
    predictions = []
    for home_team, away_team in zip(matches["home_team"], matches["away_team"], strict=True):
        predictions.append(model.predict_1x2(home_team, away_team, max_goals=max_goals))

    prediction_df = pd.DataFrame(predictions)
    prediction_df = prediction_df.rename(
        columns={
            "home_prob": f"{prefix}_home_prob",
            "draw_prob": f"{prefix}_draw_prob",
            "away_prob": f"{prefix}_away_prob",
            "home_xg": f"{prefix}_home_xg",
            "away_xg": f"{prefix}_away_xg",
        }
    )

    return pd.concat([matches.reset_index(drop=True), prediction_df], axis=1)
