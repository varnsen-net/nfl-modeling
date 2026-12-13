"""Extraction: turn raw local files into per-game facts.

Reads ``games.csv`` and the play-by-play Parquet files and returns an
``ExtractedTables`` (see ``nfl_modeling.contracts`` for what it guarantees).
Every fact describes a single game; nothing here aggregates across games.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nfl_modeling.contracts import ExtractedTables
from nfl_modeling.errors import StageError
from nfl_modeling.extract.plays import enrich_plays, read_plays, team_game_stats
from nfl_modeling.extract.schedule import (
    read_games,
    schedule_table,
    team_games_from_schedule,
)


if TYPE_CHECKING:
    import polars as pl

    from nfl_modeling.config import PathsConfig


def extract_all(paths: PathsConfig, *, seasons: tuple[int, ...]) -> ExtractedTables:
    """Extract schedule and team-game tables for ``seasons``.

    Reads the play-by-play file for every season in ``seasons``.
    """
    games: pl.DataFrame = read_games(paths.raw_games, seasons=seasons)
    plays: pl.LazyFrame = enrich_plays(read_plays([paths.pbp_parquet(s) for s in seasons]))
    stats: pl.DataFrame = team_game_stats(plays)
    scheduled: pl.DataFrame = team_games_from_schedule(games)

    # The left join below would silently drop these. A null team never matches, so
    # counted plays without a posteam are caught too.
    unmatched: pl.DataFrame = stats.join(scheduled, on=["game_id", "team"], how="anti")
    if unmatched.height:
        raise StageError(
            f"{unmatched.height} play-by-play team-game(s) have no schedule entry. "
            "If a team has relocated, add it to FRANCHISE_CODES. "
            f"e.g.\n{unmatched.head(5)}"
        )

    team_games: pl.DataFrame = (
        scheduled
        .join(stats, on=["game_id", "team"], how="left")
        .sort("season", "week", "game_id", "team")
    )
    return ExtractedTables(schedule=schedule_table(games), team_games=team_games)
