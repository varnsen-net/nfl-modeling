"""Turn nflverse play-by-play into per-team-game stats.

Two steps. ``enrich_plays`` decides what each play counts as, and
``team_game_stats`` adds those plays up. Adding a stat usually means a flag in
the first and a line or two in the second.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import polars.selectors as cs


if TYPE_CHECKING:
    from pathlib import Path


# Columns from models fit on every season, including seasons after the play: EPA,
# win probability, completion probability, expected yards. Using one would leak
# the future in a way no test here can detect, so they're removed on read.
# Referencing one anywhere downstream is then a loud ColumnNotFoundError.
BANNED_COLUMNS = r"^(ep|cp|cpoe|wp|success|xpass|pass_oe)$|epa|wpa|_wp|_prob$|xyac"


def read_plays(pbp_paths: list[Path]) -> pl.LazyFrame:
    """Scan play-by-play files, without the columns we must never use."""
    return pl.scan_parquet(pbp_paths).drop(cs.matches(BANNED_COLUMNS))


def enrich_plays(plays: pl.LazyFrame) -> pl.LazyFrame:
    """Decide what each play counts as, one row per play.

    ``team_game_stats`` only counts plays with an ``is_*`` flag set, so name a
    helper column something else if it isn't meant to count. Logic that takes
    more than an expression can be a function from plays to plays, added with
    ``.pipe``. Rules that parse play descriptions need tests using real ones.
    """
    return plays.with_columns(
        # Every scrimmage play, sacks and scrambles included. Kneels and spikes
        # have their own play types, so they're left out, and so are two-point tries.
        is_offense=pl.col("play_type").is_in(["pass", "run"]) & (pl.col("two_point_attempt") == 0),
    )


def count(flag: str) -> pl.Expr:
    """Number of plays with ``flag`` set."""
    return pl.col(flag).sum().cast(pl.Int64)


def yards_on(flag: str) -> pl.Expr:
    """Sum of ``yards_gained`` on plays with ``flag`` set."""
    return pl.col("yards_gained").filter(flag).sum().cast(pl.Int64)


def team_game_stats(plays: pl.LazyFrame) -> pl.DataFrame:
    """Add up enriched plays for each (game_id, team).

    A team with no counted plays at all gets no row, so the contract's check that
    played games have every fact can catch it. A team with some counted plays but
    none of a given kind gets a zero for that kind.
    """
    return (
        plays
        .filter(pl.any_horizontal(cs.starts_with("is_")))
        .group_by("game_id", team="posteam")
        .agg(
            plays_on_offense=count("is_offense"),
            # yards_gained is net of sacks and leaves out penalty and return yards.
            net_yards_offense=yards_on("is_offense"),
        )
        .collect()
    )
