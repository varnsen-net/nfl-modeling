"""Tests for combining the schedule and features into one row per game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from game_tables import GAMES, LOOKBACK, make_tables
import polars as pl
from polars.testing import assert_frame_equal

from nfl_modeling.features import build_features
from nfl_modeling.matchups import build_matchups


if TYPE_CHECKING:
    from nfl_modeling.contracts import ExtractedTables


def test_object_team_alternates_and_orients_margin_and_home_field() -> None:
    tables: ExtractedTables = make_tables()

    games: pl.DataFrame = build_matchups(tables.schedule, build_features(tables.team_games, LOOKBACK)).games

    assert games.select("game_id", "obj_team", "adv_team", "home_field", "obj_margin").rows() == [
        ("2023_17_A_B", "A", "B", -1, -30),
        ("2024_01_A_B", "B", "A", 1, -10),
        ("2024_02_B_A", "B", "A", 0, -7),  # neutral site
        ("2024_03_A_B", "B", "A", 1, None),  # upcoming
        ("2024_04_B_A", "B", "A", -1, None),
    ]


def test_each_game_gets_its_object_teams_features() -> None:
    tables: ExtractedTables = make_tables()
    features: pl.DataFrame = build_features(tables.team_games, LOOKBACK)

    games: pl.DataFrame = build_matchups(tables.schedule, features).games

    assert games.height == len(GAMES)
    week3 = games.row(by_predicate=pl.col("game_id") == "2024_03_A_B", named=True)
    assert week3["obj_team"] == "B"
    assert (week3["nypp"], week3["opp_nypp"], week3["nypp_net"]) == (6.0, 7.0, -1.0)
    assert week3["rest_net"] == 7 - 10


def test_only_the_margin_knows_the_result() -> None:
    tables: ExtractedTables = make_tables()
    features: pl.DataFrame = build_features(tables.team_games, LOOKBACK)
    no_scores: pl.DataFrame = tables.schedule.with_columns(
        pl.lit(None, dtype=pl.Int64).alias(col) for col in ("home_score", "away_score")
    )

    games: pl.DataFrame = build_matchups(tables.schedule, features).games
    blanked: pl.DataFrame = build_matchups(no_scores, features).games

    assert blanked["obj_margin"].is_null().all()
    assert_frame_equal(games.drop("obj_margin"), blanked.drop("obj_margin"))
