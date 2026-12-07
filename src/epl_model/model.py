from __future__ import annotations

import warnings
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
    team_l2: float = 1.0,
) -> PoissonMatchModel:
    """Weighted Poisson MLE for attack/defense/home advantage.

    ``team_l2`` adds a Gaussian prior (ridge penalty 0.5 * team_l2 * theta^2)
    on every team's attack and defense parameter. It is weak (sd = 1 on the
    log-rate scale) and barely moves teams with a season of data, but it stops
    a team seen in only one or two matches from getting a divergent estimate
    (e.g. a clean sheet in a single match sending its defense to -infinity).
    """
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

    log_factorials = gammaln(home_goals + 1) + gammaln(away_goals + 1)

    def neg_log_likelihood_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        attack, defense, home_advantage = unpack_params(params)

        home_eta = home_advantage + attack[home_idx] + defense[away_idx]
        away_eta = attack[away_idx] + defense[home_idx]
        home_lambda = np.exp(home_eta)
        away_lambda = np.exp(away_eta)

        ll = home_goals * home_eta - home_lambda + away_goals * away_eta - away_lambda - log_factorials
        nll = float(-(weights_array * ll).sum()) + 0.5 * team_l2 * float(attack @ attack + defense @ defense)

        # d(-ll)/d(eta) for each side, weighted.
        home_resid = -weights_array * (home_goals - home_lambda)
        away_resid = -weights_array * (away_goals - away_lambda)

        grad_attack = np.bincount(home_idx, home_resid, n_teams) + np.bincount(away_idx, away_resid, n_teams)
        grad_defense = np.bincount(away_idx, home_resid, n_teams) + np.bincount(home_idx, away_resid, n_teams)
        grad_attack += team_l2 * attack
        grad_defense += team_l2 * defense

        # Chain rule through the sum-to-zero constraint: the last team's
        # parameter is minus the sum of the free ones.
        grad = np.empty_like(params)
        grad[: n_teams - 1] = grad_attack[:-1] - grad_attack[-1]
        grad[n_teams - 1 : (2 * n_teams) - 2] = grad_defense[:-1] - grad_defense[-1]
        grad[-1] = home_resid.sum()
        return nll, grad

    init = np.zeros((2 * n_teams) - 1)
    init[-1] = np.log((home_goals.mean() + 1e-8) / (away_goals.mean() + 1e-8))

    result = minimize(
        neg_log_likelihood_and_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 10000, "maxfun": 50000},
    )
    if not result.success:
        if not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"Poisson fit failed: {result.message}")
        warnings.warn(
            f"Poisson fit did not report convergence ({result.message}); "
            f"using the last iterate (gradient norm {np.linalg.norm(result.jac):.2e}).",
            RuntimeWarning,
            stacklevel=2,
        )

    attack, defense, home_advantage = unpack_params(result.x)
    return PoissonMatchModel(
        teams=teams,
        attack=pd.Series(attack, index=teams, name="attack"),
        defense=pd.Series(defense, index=teams, name="defense"),
        home_advantage=float(home_advantage),
    )


def fit_poisson_model(matches: pd.DataFrame, team_l2: float = 1.0) -> PoissonMatchModel:
    return fit_weighted_poisson_model(matches, team_l2=team_l2)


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
