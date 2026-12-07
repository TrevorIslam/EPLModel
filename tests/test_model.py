import numpy as np
import pandas as pd
import pytest

from epl_model.backtest import run_value_backtest
from epl_model.evaluation import add_market_probabilities, add_match_results
from epl_model.improved_model import _chronological_split, compute_time_decay_weights
from epl_model.model import PoissonMatchModel, fit_weighted_poisson_model
from epl_model.pipeline import chronological_train_test_split


def make_matches(n_days=60, per_day=3, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    rows = []
    start = pd.Timestamp("2020-01-01")
    for d in range(n_days):
        for _ in range(per_day):
            home, away = rng.choice(teams, size=2, replace=False)
            rows.append(
                {
                    "date": start + pd.Timedelta(days=d),
                    "home_team": home,
                    "away_team": away,
                    "home_goals": rng.poisson(1.5),
                    "away_goals": rng.poisson(1.1),
                    "home_odds": rng.uniform(1.5, 4.0),
                    "draw_odds": rng.uniform(3.0, 4.0),
                    "away_odds": rng.uniform(2.0, 6.0),
                    "season": "2020-21",
                }
            )
    return pd.DataFrame(rows)


def test_no_vig_probabilities_sum_to_one_and_preserve_ratios():
    df = pd.DataFrame({"home_odds": [2.0, 1.5], "draw_odds": [3.4, 4.2], "away_odds": [3.8, 7.0]})
    out = add_market_probabilities(df)
    total = out[["market_home_prob", "market_draw_prob", "market_away_prob"]].sum(axis=1)
    np.testing.assert_allclose(total, 1.0)
    # Overround is the sum of raw implied probabilities, which is > 1 for a book with margin.
    np.testing.assert_allclose(out["market_overround"].iloc[0], 1 / 2.0 + 1 / 3.4 + 1 / 3.8)
    assert (out["market_overround"] > 1).all()
    # Proportional normalization keeps the ratio of implied probabilities.
    np.testing.assert_allclose(out["market_home_prob"] / out["market_away_prob"], df["away_odds"] / df["home_odds"])


@pytest.mark.parametrize("home_rate,away_rate", [(0.3, 0.2), (1.5, 1.1), (3.5, 0.4)])
def test_poisson_outcome_probabilities_sum_to_one(home_rate, away_rate):
    model = PoissonMatchModel(
        teams=["A", "B"],
        attack=pd.Series({"A": np.log(home_rate), "B": np.log(away_rate)}),
        defense=pd.Series({"A": 0.0, "B": 0.0}),
        home_advantage=0.0,
    )
    probs = model.predict_1x2("A", "B", max_goals=10)
    assert probs["home_prob"] + probs["draw_prob"] + probs["away_prob"] == pytest.approx(1.0)
    assert probs["home_xg"] == pytest.approx(home_rate)
    assert probs["away_xg"] == pytest.approx(away_rate)


def test_poisson_grid_truncation_loses_little_mass():
    # Before renormalization, the 0..10 goal grid should already hold almost all the mass
    # for realistic rates, so the renormalization is a small correction.
    from scipy.stats import poisson

    grid = np.arange(11)
    mass = np.outer(poisson.pmf(grid, 3.0), poisson.pmf(grid, 2.0)).sum()
    assert mass > 0.999


def test_chronological_split_has_no_date_overlap():
    matches = make_matches()
    train, test = chronological_train_test_split(matches, test_fraction=0.2)
    assert len(train) + len(test) == len(matches)
    assert train["date"].max() < test["date"].min()
    # Inner validation split used to pick the half-life has the same property.
    tune_train, tune_val = _chronological_split(train, validation_fraction=0.2)
    assert tune_train["date"].max() < tune_val["date"].min()


def test_split_moves_cut_off_a_shared_date():
    # 10 matches, 2 per day: an 80/20 cut at index 8 lands on a day boundary,
    # but a 75/25 cut (index 7) would split a day, so it must move back to 6.
    matches = make_matches(n_days=5, per_day=2)
    train, test = chronological_train_test_split(matches, test_fraction=0.25)
    assert len(train) == 6
    assert train["date"].max() < test["date"].min()


def test_time_decay_weights():
    matches = make_matches(n_days=10, per_day=1)
    ref = matches["date"].max()
    w = compute_time_decay_weights(matches, half_life_days=3.0, reference_date=ref)
    assert w.iloc[-1] == pytest.approx(1.0)
    assert w.iloc[-4] == pytest.approx(0.5)  # 3 days old
    np.testing.assert_allclose(compute_time_decay_weights(matches, float("inf")), 1.0)


def test_fit_recovers_home_advantage_and_is_finite_for_sparse_team():
    matches = make_matches(n_days=300, per_day=3, seed=1)
    # One team that appears exactly once and keeps a clean sheet: without the
    # prior its defense parameter would diverge.
    extra = matches.iloc[[0]].copy()
    extra["home_team"], extra["away_team"] = "Newcomer", "T0"
    extra["home_goals"], extra["away_goals"] = 2, 0
    model = fit_weighted_poisson_model(pd.concat([matches, extra], ignore_index=True))
    assert model.home_advantage == pytest.approx(np.log(1.5 / 1.1), abs=0.08)
    assert np.isfinite(model.defense["Newcomer"]) and model.defense["Newcomer"] > -1.0


def test_backtest_profit_arithmetic():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "season": "2023-24",
            "home_team": ["A", "B", "C"],
            "away_team": ["X", "Y", "Z"],
            "result": ["H", "A", "D"],
            "home_odds": [2.0, 2.0, 2.0],
            "draw_odds": [3.0, 3.0, 3.0],
            "away_odds": [4.0, 4.0, 4.0],
            # model likes home in match 1 (wins), home in match 2 (loses), nothing in match 3
            "model_home_prob": [0.60, 0.60, 0.48],
            "model_draw_prob": [0.25, 0.25, 0.30],
            "model_away_prob": [0.15, 0.15, 0.22],
            "market_home_prob": [0.48, 0.48, 0.48],
            "market_draw_prob": [0.30, 0.30, 0.30],
            "market_away_prob": [0.22, 0.22, 0.22],
        }
    )
    bets, summary = run_value_backtest(df, edge_threshold=0.05)
    assert list(bets["bet_outcome"]) == ["H", "H"]
    assert list(bets["profit"]) == [1.0, -1.0]  # 1 unit at odds 2.0: +1 if won, -1 if lost
    assert summary["bets"].iloc[0] == 2
    assert summary["profit"].iloc[0] == pytest.approx(0.0)
    assert summary["roi"].iloc[0] == pytest.approx(0.0)
    assert list(bets["cumulative_profit"]) == [1.0, 0.0]


def test_add_match_results():
    df = pd.DataFrame({"home_goals": [2, 1, 0], "away_goals": [0, 1, 3]})
    assert list(add_match_results(df)["result"]) == ["H", "D", "A"]
