"""Network fetch stage: retrieve nflverse game schedules and play-by-play data.

This is the only stage permitted to perform network I/O. Everything
downstream operates strictly on local files under ``PathsConfig``.

A downloaded file only replaces the local copy once it passes validation, which
checks that the file as a whole is what it claims to be. Whether every game in it
is complete is checked later, by the contract in ``nfl_modeling.contracts``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import io
import logging
from typing import TYPE_CHECKING, Protocol

import polars as pl
import requests

from nfl_modeling.config import CURRENT_SEASON, SEASONS
from nfl_modeling.errors import StageError


if TYPE_CHECKING:
    from pathlib import Path

    from nfl_modeling.config import (
        FetchConfig,
        PathsConfig,
    )


logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "nfl-modeling/0.1"
DEFAULT_TIMEOUT_SECONDS: tuple[float, float] = (10.0, 60.0)

# Enough to recognize the right kind of file, not everything extraction happens to read.
KEY_GAMES_COLUMNS = [
    "game_id", "season", "week", "home_team", "away_team", "home_score", "away_score",
]
KEY_PBP_COLUMNS = ["game_id", "season", "week", "posteam", "home_team", "away_team"]


class BytesFetcher(Protocol):
    """Callable boundary for retrieving raw bytes from an HTTP URL."""
    def __call__(self, url: str) -> bytes: ...


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Summary of a fetch stage execution."""
    raw_games_path: Path
    raw_pbp_dir: Path
    pbp_seasons_fetched: tuple[int, ...]


def fetch_url_bytes(
    session: requests.Session,
    url: str,
    *,
    timeout: float | tuple[float, float] = DEFAULT_TIMEOUT_SECONDS,
) -> bytes:
    """Fetch raw bytes from ``url`` using ``session``."""
    try:
        response: requests.Response = session.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise StageError(f"Failed to fetch {url}: {exc}") from exc
    return response.content


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path``, leaving any existing file alone unless the write succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


def validate_games_bytes(payload: bytes) -> None:
    """Raise unless ``payload`` is a CSV with the key columns and at least one game."""
    games: pl.DataFrame = pl.read_csv(
        io.BytesIO(payload), columns=KEY_GAMES_COLUMNS, infer_schema=False
    )
    if games.is_empty():
        raise StageError("The downloaded schedule has no games.")


def validate_pbp_bytes(payload: bytes, *, season: int) -> None:
    """Raise unless ``payload`` is a Parquet file with the key columns and only ``season``'s plays."""
    plays: pl.DataFrame = pl.read_parquet(io.BytesIO(payload), columns=KEY_PBP_COLUMNS)
    seasons: list[int] = plays["season"].unique().to_list()  # empty if the file has no rows
    if seasons != [season]:
        raise StageError(
            f"The play-by-play downloaded for {season} should only have that season, "
            f"but has {sorted(seasons)}."
        )


def seasons_to_fetch(paths: PathsConfig, cfg: FetchConfig) -> tuple[int, ...]:
    """Return the seasons in ``cfg``, or else the current one plus any missing locally."""
    if cfg.seasons is not None:
        return cfg.seasons
    missing = [s for s in SEASONS if not paths.pbp_parquet(s).exists()]
    return tuple(sorted({CURRENT_SEASON, *missing}))


def fetch_with_fetcher(
    paths: PathsConfig,
    cfg: FetchConfig,
    fetcher: BytesFetcher,
) -> FetchResult:
    """Refresh ``games.csv`` and fetch target play-by-play Parquet files."""
    logger.info("[fetch] Refreshing games schedule from %s", cfg.games_url)
    games_bytes = fetcher(cfg.games_url)
    validate_games_bytes(games_bytes)
    write_bytes_atomic(paths.raw_games, games_bytes)
    logger.info("[fetch] Saved %s", paths.raw_games)

    seasons: tuple[int, ...] = seasons_to_fetch(paths, cfg)
    logger.info("[fetch] Fetching play-by-play data for %d season(s)", len(seasons))
    for season in seasons:
        url = cfg.pbp_url_template.format(season=season)
        dest: Path = paths.pbp_parquet(season)
        logger.info("[fetch] Downloading PBP season %d -> %s", season, dest)
        parquet_bytes = fetcher(url)
        validate_pbp_bytes(parquet_bytes, season=season)
        write_bytes_atomic(dest, parquet_bytes)

    return FetchResult(
        raw_games_path=paths.raw_games,
        raw_pbp_dir=paths.raw_pbp_dir,
        pbp_seasons_fetched=seasons,
    )


def run_fetch(
    paths: PathsConfig,
    cfg: FetchConfig,
    *,
    fetcher: BytesFetcher | None = None,
) -> FetchResult:
    """Refresh ``games.csv`` and fetch target play-by-play Parquet files.

    Inject ``fetcher`` in tests to exercise fetch logic offline.
    """
    if fetcher is not None:
        return fetch_with_fetcher(paths, cfg, fetcher)

    with requests.Session() as session:
        session.headers["User-Agent"] = DEFAULT_USER_AGENT
        return fetch_with_fetcher(
            paths,
            cfg,
            partial(fetch_url_bytes, session),
        )
