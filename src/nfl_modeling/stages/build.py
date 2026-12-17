"""Build stage: turn raw local files into one row of features per game.

Three steps, passing tables in memory:

1. ``extract``: what happened, for each team in each game.
2. ``features``: what we knew, from each team's side, going into each game.
3. ``matchups``: one row per game.

The steps don't import each other. What each can rely on is in
``nfl_modeling.contracts``. This stage never touches the network.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from nfl_modeling.extract import extract_all
from nfl_modeling.features import build_features
from nfl_modeling.matchups import build_matchups


if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl

    from nfl_modeling.config import BuildConfig, PathsConfig
    from nfl_modeling.contracts import ExtractedTables, Matchups


logger = logging.getLogger(__name__)


def run_build(paths: PathsConfig, cfg: BuildConfig) -> None:
    """Build the feature table and write it to ``paths.features``."""
    logger.info("[build] Building seasons %d-%d", cfg.seasons[0], cfg.seasons[-1])
    tables: ExtractedTables = extract_all(paths, seasons=cfg.seasons)
    features: pl.DataFrame = build_features(tables.team_games, cfg.lookback)
    matchups: Matchups = build_matchups(tables.schedule, features)
    write_parquet(paths.features, matchups.games)

    upcoming: int = matchups.games["obj_margin"].null_count()
    logger.info(
        "[build] Wrote %d games (%d upcoming) -> %s",
        matchups.games.height,
        upcoming,
        paths.features,
    )


def write_parquet(path: Path, df: pl.DataFrame) -> None:
    """Write ``df`` to ``path``, leaving any existing file alone unless the write succeeds."""
    tmp_path: Path = path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)
