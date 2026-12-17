"""Features: what we knew going into each game, from each team's side.

Takes ``team_games`` (see ``nfl_modeling.contracts``) and returns the same rows,
with each game's facts replaced by features. Two steps: work out what we knew
about each team, then compare it with its opponent.

Most features are a line in each step of ``build_features``. One that takes more
than an expression can be a function from table to table, added with ``.pipe``.
"""

from __future__ import annotations

import polars as pl

from nfl_modeling.contracts import fact_columns
from nfl_modeling.errors import StageError


PYTHAG_EXPONENT = 2.77

# Columns about the game or the pairing, so there's no opponent's version to add.
SHARED_COLUMNS = ("game_id", "season", "week", "team", "opponent", "home_field")


def build_features(team_games: pl.DataFrame, lookback: int) -> pl.DataFrame:
    """Build one row of features per team per game, as of kickoff."""
    # What we knew about each team. Dropping the facts keeps a game's own result
    # out of everything after this.
    teams: pl.DataFrame = team_games.with_columns(
        pythag=pythag(last_n_games("points_for", lookback), last_n_games("points_against", lookback)),
        # Net yards per offensive play, sacks and scrambles included.
        nypp=last_n_games("net_yards_offense", lookback) / last_n_games("plays_on_offense", lookback),
    ).drop(fact_columns(team_games))

    # How the two teams compare.
    features: pl.DataFrame = with_opponent(teams).with_columns(
        log5_pythag=log5(pl.col("pythag"), pl.col("opp_pythag")),
        nypp_net=pl.col("nypp") - pl.col("opp_nypp"),
        rest_net=pl.col("rest_days") - pl.col("opp_rest_days"),
    )

    require_same_rows(features, team_games)
    return features


def last_n_games(fact: str, lookback: int) -> pl.Expr:
    """Sum of ``fact`` over the team's previous ``lookback`` played games, across seasons.

    Null until a team has ``lookback`` games behind it. Unplayed games add nothing, so a
    game several weeks out gets the total as of the last played game.
    """
    return (
        pl.col(fact)
        .rolling_sum(lookback)
        .forward_fill()
        .shift(1)
        .over("team", order_by=["season", "week"])
    )


def pythag(points_for: pl.Expr, points_against: pl.Expr) -> pl.Expr:
    """Pythagorean expectation: the win rate we'd expect from points scored and allowed."""
    pf: pl.Expr = points_for.cast(pl.Float64).pow(PYTHAG_EXPONENT)
    pa: pl.Expr = points_against.cast(pl.Float64).pow(PYTHAG_EXPONENT)
    return pf / (pf + pa)


def log5(p_a: pl.Expr, p_b: pl.Expr) -> pl.Expr:
    """Probability that A beats B, given each one's win expectancy (Bill James' log5).

    Undefined when both are 0 or both are 1, such as two teams that were each shut
    out in week 1. That gives null.
    """
    return ((p_a - p_a * p_b) / (p_a + p_b - 2 * p_a * p_b)).fill_nan(None)


def with_opponent(teams: pl.DataFrame) -> pl.DataFrame:
    """Add the opponent's value of every team column, as ``opp_<column>``."""
    opponents: pl.DataFrame = teams.select(
        "game_id",
        pl.col("team").alias("opponent"),
        pl.exclude(SHARED_COLUMNS).name.prefix("opp_"),
    )
    return teams.join(opponents, on=["game_id", "opponent"], how="left", validate="1:1")


def require_same_rows(features: pl.DataFrame, team_games: pl.DataFrame) -> None:
    """Raise ``StageError`` unless both tables have the same (game_id, team) rows."""
    keys = ["game_id", "team"]
    if not features.select(keys).sort(keys).equals(team_games.select(keys).sort(keys)):
        raise StageError(
            "Building features added or dropped team-games: "
            f"{team_games.height} row(s) in, {features.height} out."
        )
