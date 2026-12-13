"""The contracts between pipeline steps.

``ExtractedTables`` is what extraction hands to the rest of the build.
``Matchups`` is what build hands to training. The steps on either side don't
import each other: this module is the only thing they share.

Constructing either one runs its checks, so code that receives one can trust it.
The checks are about what the data means, not about bookkeeping column names
(polars already fails loudly on a missing column).

ExtractedTables
---------------
``schedule``: one row per game (played or upcoming). ``home_team`` and
``away_team`` are the schedule's listing; at neutral sites (``neutral_site``)
neither team is actually at home. Team codes in both tables are the franchise's
current one, even for seasons before it moved.

``team_games``: one row per team per game, holding what happened in *that*
game only. Nothing here looks across games; any aggregation over time belongs
to feature building.

Every ``team_games`` column not in ``PREGAME_COLUMNS`` is a fact: something only
known once the game has been played. A new column is treated as a fact without
being listed anywhere, so it gets every check below, and the leakage test too.

Matchups
--------
``games``: one row per game (played or upcoming), from the object team's side.
Every column that isn't an identifier or the outcome is a feature, so a new
feature is covered without being listed anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from nfl_modeling.errors import StageError


# Known before kickoff, so present even for upcoming games.
PREGAME_COLUMNS: tuple[str, ...] = (
    "game_id",
    "season",
    "week",
    "team",
    "opponent",
    "home_field",  # +1 at home, -1 away, 0 for both teams at a neutral site.
    "rest_days",
)

# The columns of ``Matchups.games`` that aren't features.
MATCHUP_ID_COLUMNS: tuple[str, ...] = (
    "game_id",
    "season",
    "week",
    "game_type",
    "obj_team",
    "adv_team",
)
OUTCOME_COLUMN = "obj_margin"  # Object team's points minus the other's. Null if unplayed.


@dataclass(frozen=True, slots=True)
class ExtractedTables:
    """Validated output of extraction and input to feature building."""

    schedule: pl.DataFrame
    team_games: pl.DataFrame

    def __post_init__(self) -> None:
        require_unique(self.schedule, ["game_id"], name="schedule")
        require_unique(self.team_games, ["team", "season", "week"], name="team_games")
        require_two_teams_per_game(self.schedule, self.team_games)
        require_home_field_matches_schedule(self.schedule, self.team_games)
        require_not_null(self.team_games, list(PREGAME_COLUMNS), name="team_games")
        require_facts_only_for_played_games(self.team_games)


@dataclass(frozen=True, slots=True)
class Matchups:
    """Validated output of the build stage and input to training.

    Build creates one before writing ``features.parquet``. Anything that reads the
    file should create one from it, so the same checks run on both sides.
    """

    games: pl.DataFrame

    def __post_init__(self) -> None:
        require_unique(self.games, ["game_id"], name="matchups")
        require_finite(self.games, feature_columns(self.games), name="matchups")


def fact_columns(team_games: pl.DataFrame) -> list[str]:
    """Return the columns of ``team_games`` that are only known after the game."""
    return [col for col in team_games.columns if col not in PREGAME_COLUMNS]


def feature_columns(games: pl.DataFrame) -> list[str]:
    """Return the columns of ``Matchups.games`` that a model may use."""
    return [col for col in games.columns if col not in (*MATCHUP_ID_COLUMNS, OUTCOME_COLUMN)]


def require_unique(df: pl.DataFrame, keys: list[str], *, name: str) -> None:
    """Raise ``StageError`` if any combination of ``keys`` appears more than once."""
    dupes: pl.DataFrame = df.group_by(keys).len().filter(pl.col("len") > 1)
    if dupes.height:
        raise StageError(
            f"{name} has {dupes.height} duplicate {tuple(keys)} key(s), e.g.\n"
            f"{dupes.head(5)}"
        )


def require_two_teams_per_game(
    schedule: pl.DataFrame, team_games: pl.DataFrame
) -> None:
    """Raise ``StageError`` unless every scheduled game has rows for exactly its two teams."""
    per_game: pl.DataFrame = team_games.group_by("game_id").agg(pl.col("team").sort().alias("teams"))
    bad: pl.DataFrame = (
        schedule
        .join(per_game, on="game_id", how="left")
        .filter(
            pl.col("teams").is_null()
            | (pl.col("teams") != pl.concat_list(
                pl.min_horizontal("home_team", "away_team"),
                pl.max_horizontal("home_team", "away_team"),
            ))
        )
    )
    extra: pl.DataFrame = team_games.join(schedule, on="game_id", how="anti")
    if bad.height or extra.height:
        raise StageError(
            "team_games does not line up with schedule: "
            f"{bad.height} game(s) without exactly their two teams, "
            f"{extra.height} row(s) for games not in the schedule. e.g.\n{bad.head(5)}"
        )


def require_home_field_matches_schedule(
    schedule: pl.DataFrame, team_games: pl.DataFrame
) -> None:
    """Raise ``StageError`` unless each row's ``home_field`` agrees with the schedule.

    Checked per row, not per game, so swapped signs (home team at -1) are caught.
    Assumes ``require_two_teams_per_game`` has passed.
    """
    expected: pl.Expr = (
        pl.when("neutral_site").then(0)
        .when(pl.col("team") == pl.col("home_team")).then(1)
        .otherwise(-1)
    )
    bad: pl.DataFrame = (
        team_games
        .join(schedule.select("game_id", "home_team", "neutral_site"), on="game_id")
        .filter(pl.col("home_field") != expected)
    )
    if bad.height:
        raise StageError(
            f"{bad.height} team-game row(s) have a home_field that disagrees with "
            f"the schedule, e.g.\n"
            f"{bad.select('game_id', 'team', 'home_team', 'neutral_site', 'home_field').head(5)}"
        )


def require_not_null(df: pl.DataFrame, columns: list[str], *, name: str) -> None:
    """Raise ``StageError`` if any of ``columns`` contains a null."""
    counts: dict[str, int] = df.select(pl.col(*columns).null_count()).row(0, named=True)
    nulls = {col: n for col, n in counts.items() if n}
    if nulls:
        raise StageError(f"{name} has unexpected nulls: {nulls}")


def require_finite(df: pl.DataFrame, columns: list[str], *, name: str) -> None:
    """Raise ``StageError`` if any of ``columns`` contains NaN or inf. Null is fine."""
    bad = [
        col for col in columns
        if df[col].dtype.is_float() and not df[col].is_finite().all()
    ]
    if bad:
        raise StageError(f"{name} has NaN or inf in: {bad}")


def require_facts_only_for_played_games(team_games: pl.DataFrame) -> None:
    """Raise ``StageError`` unless played games have every fact and unplayed games have none.

    A game counts as played when ``points_for`` is known. Catches, for example,
    a schedule that has a final score before play-by-play has the game, or
    play-by-play for a game the schedule hasn't finished.
    """
    facts: list[str] = fact_columns(team_games)
    played: pl.Expr = pl.col("points_for").is_not_null()
    incomplete: pl.DataFrame = team_games.filter(played, pl.any_horizontal(pl.col(*facts).is_null()))
    if incomplete.height:
        raise StageError(
            f"{incomplete.height} played team-game row(s) are missing facts, e.g.\n"
            f"{incomplete.head(5)}"
        )
    premature: pl.DataFrame = team_games.filter(~played, pl.any_horizontal(pl.col(*facts).is_not_null()))
    if premature.height:
        raise StageError(
            f"{premature.height} unplayed team-game row(s) already have facts, e.g.\n"
            f"{premature.head(5)}"
        )
