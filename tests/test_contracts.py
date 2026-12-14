"""Tests for the contracts between pipeline steps."""

from __future__ import annotations

from game_tables import make_tables
import polars as pl
import pytest

from nfl_modeling.contracts import (
    ExtractedTables,
    Matchups,
    feature_columns,
)
from nfl_modeling.errors import StageError


def test_extracted_tables_rejects_scheduled_game_without_team_rows() -> None:
    tables: ExtractedTables = make_tables()

    with pytest.raises(StageError, match="does not line up"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.filter(pl.col("game_id") != "2024_01_A_B"),
        )


def test_extracted_tables_rejects_team_playing_twice_in_a_week() -> None:
    """Otherwise "earlier games" would be ambiguous."""
    tables: ExtractedTables = make_tables()
    week: pl.Expr = pl.when(pl.col("game_id") == "2024_02_B_A").then(1).otherwise(pl.col("week"))

    with pytest.raises(StageError, match="duplicate"):
        ExtractedTables(
            schedule=tables.schedule.with_columns(week=week),
            team_games=tables.team_games.with_columns(week=week),
        )


def test_extracted_tables_rejects_null_pregame_column() -> None:
    tables: ExtractedTables = make_tables()
    rest_days: pl.Expr = pl.when(pl.col("game_id") != "2024_03_A_B").then(pl.col("rest_days"))

    with pytest.raises(StageError, match="rest_days"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.with_columns(rest_days=rest_days),
        )


def test_extracted_tables_rejects_home_field_at_neutral_site() -> None:
    tables: ExtractedTables = make_tables()
    home_field: pl.Expr = pl.when(pl.col("game_id") == "2024_02_B_A").then(1).otherwise("home_field")

    with pytest.raises(StageError, match="home_field"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.with_columns(home_field=home_field.cast(pl.Int8)),
        )


def test_extracted_tables_rejects_swapped_home_field() -> None:
    tables: ExtractedTables = make_tables()

    with pytest.raises(StageError, match="home_field"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.with_columns(home_field=-pl.col("home_field")),
        )


def test_extracted_tables_rejects_unlisted_new_fact_missing_from_played_game() -> None:
    tables: ExtractedTables = make_tables()

    with pytest.raises(StageError, match="missing facts"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.with_columns(rush_yards=pl.lit(None, dtype=pl.Int64)),
        )


def test_extracted_tables_rejects_facts_for_unplayed_game() -> None:
    tables: ExtractedTables = make_tables()

    with pytest.raises(StageError, match="unplayed"):
        ExtractedTables(
            schedule=tables.schedule,
            team_games=tables.team_games.with_columns(pl.col("plays_on_offense").fill_null(60)),
        )


def matchup_games() -> pl.DataFrame:
    return pl.DataFrame({
        "game_id": ["2024_01_A_B", "2024_02_B_A"],
        "season": [2024, 2024],
        "week": [1, 2],
        "game_type": ["REG", "REG"],
        "obj_team": ["A", "B"],
        "adv_team": ["B", "A"],
        "obj_margin": [3, None],
        "home_field": [-1, -1],
        "nypp_net": [None, 1.5],
    })


def test_matchups_allow_null_features_and_outcomes() -> None:
    games: pl.DataFrame = Matchups(matchup_games()).games

    assert feature_columns(games) == ["home_field", "nypp_net"]


def test_matchups_reject_duplicate_games() -> None:
    games: pl.DataFrame = matchup_games()

    with pytest.raises(StageError, match="duplicate"):
        Matchups(pl.concat([games, games.head(1)]))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_matchups_reject_nonfinite_value_in_any_feature(bad_value: float) -> None:
    new_feature = pl.Series("new_feature", [None, bad_value])

    with pytest.raises(StageError, match="new_feature"):
        Matchups(matchup_games().with_columns(new_feature))
