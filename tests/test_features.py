"""Tests for feature building, using hand-built tables."""

from __future__ import annotations

from game_tables import GAMES, LOOKBACK, make_tables
import polars as pl
from polars.testing import assert_frame_equal
import pytest

from nfl_modeling.contracts import fact_columns
from nfl_modeling.errors import StageError
from nfl_modeling.features import (
    PYTHAG_EXPONENT,
    build_features,
    last_n_games,
    log5,
    require_same_rows,
)


def test_last_n_games_uses_the_previous_n_played_games_across_seasons() -> None:
    team_games: pl.DataFrame = make_tables().team_games

    team_a: pl.DataFrame = (
        team_games
        .select("game_id", "team", allowed=last_n_games("points_against", LOOKBACK))
        .filter(pl.col("team") == "A")
        .sort("game_id")
    )

    # A allowed 30, 10, 7, then two unplayed games.
    assert team_a.select("game_id", "allowed").rows() == [
        ("2023_17_A_B", None),  # no games behind it
        ("2024_01_A_B", None),  # only one game behind it
        ("2024_02_B_A", 40),    # 2023 week 17 + 2024 week 1: carries across seasons
        ("2024_03_A_B", 17),    # weeks 1-2: 2023 has dropped out of the window
        ("2024_04_B_A", 17),    # week 3 unplayed: carry weeks 1-2 forward
    ]


def test_features_compare_each_team_with_its_opponent() -> None:
    features: pl.DataFrame = build_features(make_tables().team_games, LOOKBACK)

    week3: pl.DataFrame = features.filter(pl.col("game_id") == "2024_03_A_B")
    a = week3.row(by_predicate=pl.col("team") == "A", named=True)
    b = week3.row(by_predicate=pl.col("team") == "B", named=True)
    # Through week 2: A scored 34 and allowed 17, so B is the reverse.
    pythag_a = 34**PYTHAG_EXPONENT / (34**PYTHAG_EXPONENT + 17**PYTHAG_EXPONENT)
    pythag_b = 1 - pythag_a
    assert a["pythag"] == b["opp_pythag"] == pytest.approx(pythag_a)
    assert b["pythag"] == a["opp_pythag"] == pytest.approx(pythag_b)
    assert a["log5_pythag"] == pytest.approx(
        pythag_a * (1 - pythag_b) / (pythag_a + pythag_b - 2 * pythag_a * pythag_b)
    )
    assert a["log5_pythag"] + b["log5_pythag"] == pytest.approx(1)
    assert a["nypp_net"] == pytest.approx(350 / 50 - 360 / 60)
    assert b["nypp_net"] == pytest.approx(360 / 60 - 350 / 50)
    assert (a["rest_net"], b["rest_net"]) == (10 - 7, 7 - 10)


def test_features_are_null_until_a_full_window_of_games() -> None:
    features: pl.DataFrame = build_features(make_tables().team_games, LOOKBACK)

    # Each team has one game behind it, fewer than LOOKBACK.
    week1: pl.DataFrame = features.filter(pl.col("game_id") == "2024_01_A_B")

    assert week1.select("pythag", "nypp", "log5_pythag", "nypp_net").null_count().row(0) == (2,) * 4
    assert week1["rest_net"].null_count() == 0  # known before kickoff


@pytest.mark.parametrize(
    ("season", "week", "affects_later_games"),
    [(2023, 17, True), (2024, 1, True), (2024, 2, True), (2024, 3, False)],
)
def test_features_never_use_facts_from_the_same_week_or_later(
    season: int, week: int, affects_later_games: bool
) -> None:
    """Leakage guard: blanking every fact from a week on can only change later features."""
    team_games: pl.DataFrame = make_tables().team_games
    this_week: pl.Expr = (pl.col("season") == season) & (pl.col("week") == week)
    later: pl.Expr = (pl.col("season") > season) | (
        (pl.col("season") == season) & (pl.col("week") > week)
    )
    # Every fact, without listing them, so a new fact can't be left out of this test.
    blanked: pl.DataFrame = team_games.with_columns(
        pl.when(~(this_week | later)).then(pl.col(fact)).alias(fact)
        for fact in fact_columns(team_games)
    )

    before: pl.DataFrame = build_features(team_games, LOOKBACK).sort("game_id", "team")
    after: pl.DataFrame = build_features(blanked, LOOKBACK).sort("game_id", "team")

    assert_frame_equal(before.filter(~later), after.filter(~later))
    # Guard against a vacuous pass: the blanked facts do matter to later games.
    assert before.filter(later).equals(after.filter(later)) != affects_later_games


def test_features_keep_one_row_per_team_game_and_no_facts() -> None:
    team_games: pl.DataFrame = make_tables().team_games

    features: pl.DataFrame = build_features(team_games, LOOKBACK)

    assert features.height == 2 * len(GAMES)
    facts: list[str] = fact_columns(team_games)
    assert not {*facts, *(f"opp_{fact}" for fact in facts)} & set(features.columns)


def test_require_same_rows_rejects_dropped_and_swapped_rows() -> None:
    team_games: pl.DataFrame = make_tables().team_games
    require_same_rows(team_games.reverse(), team_games)  # order doesn't matter

    with pytest.raises(StageError, match="added or dropped"):
        require_same_rows(team_games.head(-1), team_games)
    with pytest.raises(StageError, match="added or dropped"):
        require_same_rows(pl.concat([team_games.head(-1), team_games.head(1)]), team_games)


def test_log5_returns_null_instead_of_nan() -> None:
    df = pl.DataFrame({"a": [0.6, 1.0, 0.0], "b": [0.4, 1.0, 0.0]})

    out: list[float | None] = df.select(p=log5(pl.col("a"), pl.col("b")))["p"].to_list()

    assert out == [pytest.approx(0.36 / 0.52), None, None]
