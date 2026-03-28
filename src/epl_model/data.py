from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ODDS_COLUMN_CANDIDATES = [
    ("AvgCH", "AvgCD", "AvgCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("PSCH", "PSCD", "PSCA"),
    ("WHCH", "WHCD", "WHCA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
    ("PSH", "PSD", "PSA"),
]


def build_default_seasons(start_year: int = 2014, end_year: int = 2024) -> list[str]:
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(start_year, end_year + 1)]


DEFAULT_SEASONS = build_default_seasons()


def season_to_code(season: str) -> str:
    start_year, end_year = season.split("-")
    return f"{start_year[-2:]}{end_year[-2:]}"


def season_to_url(season: str) -> str:
    return f"https://www.football-data.co.uk/mmz4281/{season_to_code(season)}/E0.csv"


def season_to_filename(season: str) -> str:
    return f"EPL_{season}.csv"


def download_football_data_csvs(seasons: Iterable[str], out_dir: str | Path) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_files: list[Path] = []
    for season in seasons:
        csv_path = out_path / season_to_filename(season)
        if csv_path.exists():
            saved_files.append(csv_path)
            continue

        season_df = pd.read_csv(season_to_url(season))
        season_df.to_csv(csv_path, index=False)
        saved_files.append(csv_path)

    return saved_files


def _select_odds_columns(columns: Iterable[str]) -> tuple[str, str, str]:
    column_set = set(columns)
    for trio in ODDS_COLUMN_CANDIDATES:
        if all(column in column_set for column in trio):
            return trio
    raise ValueError("No supported closing-odds columns found in input data.")


def standardize_match_dataframe(raw_df: pd.DataFrame, season: str) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [column.strip() for column in df.columns]
    odds_home, odds_draw, odds_away = _select_odds_columns(df.columns)

    renamed = df.rename(
        columns={
            "Date": "date",
            "HomeTeam": "home_team",
            "AwayTeam": "away_team",
            "FTHG": "home_goals",
            "FTAG": "away_goals",
            odds_home: "home_odds",
            odds_draw: "draw_odds",
            odds_away: "away_odds",
        }
    )

    result = renamed[
        [
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "home_odds",
            "draw_odds",
            "away_odds",
        ]
    ].copy()

    result["date"] = pd.to_datetime(result["date"], format="mixed", dayfirst=True, errors="coerce")
    numeric_columns = ["home_goals", "away_goals", "home_odds", "draw_odds", "away_odds"]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["season"] = season
    result = result.dropna().sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    return result


def load_match_data(data_dir: str | Path, seasons: Iterable[str]) -> pd.DataFrame:
    data_path = Path(data_dir)
    season_frames: list[pd.DataFrame] = []

    for season in seasons:
        csv_path = data_path / season_to_filename(season)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing {csv_path}. Download the Football-Data EPL CSVs or run the pipeline with download_missing=True."
            )

        season_frames.append(standardize_match_dataframe(pd.read_csv(csv_path), season))

    matches = pd.concat(season_frames, ignore_index=True)
    matches = matches.sort_values(["date", "season", "home_team", "away_team"]).reset_index(drop=True)
    return matches
