"""Extract per-game and per-team-game facts from the nflverse schedule (games.csv)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl


if TYPE_CHECKING:
    from pathlib import Path


# Columns read from games.csv.
RAW_GAMES_COLUMNS: dict[str, pl.DataType] = {
    "game_id": pl.String(),
    "season": pl.Int64(),
    "week": pl.Int64(),
    "game_type": pl.String(),
    "home_team": pl.String(),
    "away_team": pl.String(),
    "home_score": pl.Int64(),
    "away_score": pl.Int64(),
    "location": pl.String(),
    "home_rest": pl.Int64(),
    "away_rest": pl.Int64(),
}

LOCATIONS: dict[str, bool] = {"Home": False, "Neutral": True}  # location -> neutral_site

# The schedule uses team codes from the time. Play-by-play uses the franchise's
# current code for every season, so we do too. A team missing from here fails
# loudly when extraction matches play-by-play to the schedule.
FRANCHISE_CODES: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def read_games(path: Path, *, seasons: tuple[int, ...]) -> pl.DataFrame:
    """Read the games.csv columns we use, for ``seasons`` only.

    Replaces ``location`` with a boolean ``neutral_site``, and team codes with the
    franchise's current one. ``game_id`` keeps the original codes, so the Rams are
    ``LA`` in ``2004_01_ARI_STL``.
    """
    games: pl.DataFrame = pl.read_csv(
        path,
        columns=list(RAW_GAMES_COLUMNS),
        schema_overrides=RAW_GAMES_COLUMNS,
    )
    return (
        games
        .filter(pl.col("season").is_in(seasons))
        # Strict, so a location we don't know about is an error.
        .with_columns(
            pl.col("home_team", "away_team").replace(FRANCHISE_CODES),
            neutral_site=pl.col("location").replace_strict(LOCATIONS, return_dtype=pl.Boolean),
        )
        .drop("location")
    )


def schedule_table(games: pl.DataFrame) -> pl.DataFrame:
    """One row per game. Rest days are per team, so they live in ``team_games``."""
    return games.drop("home_rest", "away_rest")


def team_games_from_schedule(games: pl.DataFrame) -> pl.DataFrame:
    """Expand each game into a row per team of schedule-derived facts.

    Points are null for games that haven't been played. ``home_field`` is +1 at
    home, -1 away, and 0 for both teams at a neutral site.
    """
    home: pl.DataFrame = games.select(
        "game_id",
        "season",
        "week",
        team=pl.col("home_team"),
        opponent=pl.col("away_team"),
        home_field=pl.when("neutral_site").then(0).otherwise(1).cast(pl.Int8),
        points_for=pl.col("home_score"),
        points_against=pl.col("away_score"),
        rest_days=pl.col("home_rest"),
    )
    away: pl.DataFrame = games.select(
        "game_id",
        "season",
        "week",
        team=pl.col("away_team"),
        opponent=pl.col("home_team"),
        home_field=pl.when("neutral_site").then(0).otherwise(-1).cast(pl.Int8),
        points_for=pl.col("away_score"),
        points_against=pl.col("home_score"),
        rest_days=pl.col("away_rest"),
    )
    return pl.concat([home, away])
