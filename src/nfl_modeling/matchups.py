"""Matchups: one row per game, ready for a model.

Each game is seen from the side of an "object" team, playing an "adversary"
team. This step picks the object team, takes that team's row of features, and
attaches the result. It's the only place features and results meet, and it
computes no features of its own.
"""

from __future__ import annotations

import polars as pl

from nfl_modeling.contracts import Matchups


def build_matchups(schedule: pl.DataFrame, features: pl.DataFrame) -> Matchups:
    """Combine each scheduled game with its object team's features."""
    games: pl.DataFrame = (
        pick_object_team(schedule)
        .join(
            features.drop("season", "week", "opponent"),  # the schedule side has these
            left_on=["game_id", "obj_team"],
            right_on=["game_id", "team"],
            how="left",
            validate="1:1",
        )
        .sort("game_id")
    )
    return Matchups(games)


def pick_object_team(schedule: pl.DataFrame) -> pl.DataFrame:
    """Pick each game's object team, and work out the margin from its side.

    Alternates by ``game_id`` order between the listed away and home teams, so a
    model sees home teams on both sides about equally often. ``obj_margin`` is
    null for upcoming games.
    """
    obj_is_listed_home: pl.Expr = pl.int_range(pl.len()) % 2 == 1
    home_margin: pl.Expr = pl.col("home_score") - pl.col("away_score")
    return schedule.sort("game_id").select(
        "game_id",
        "season",
        "week",
        "game_type",
        obj_team=pl.when(obj_is_listed_home).then("home_team").otherwise("away_team"),
        adv_team=pl.when(obj_is_listed_home).then("away_team").otherwise("home_team"),
        obj_margin=pl.when(obj_is_listed_home).then(home_margin).otherwise(-home_margin),
    )
