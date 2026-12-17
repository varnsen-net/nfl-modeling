"""Immutable configuration dataclasses for pipeline paths and stages.

Stage functions only accept the narrow configuration slice they require
(e.g., ``PathsConfig`` + ``FetchConfig``). Use ``dataclasses.replace`` or
``PathsConfig.from_data_dir(tmp_path)`` in tests to redirect all filesystem
reads and writes into an isolated directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self


DEFAULT_DATA_DIR = Path("data")

# The seasons this project works with. Bump CURRENT_SEASON once a year.
FIRST_SEASON = 2001
CURRENT_SEASON = 2026
SEASONS = tuple(range(FIRST_SEASON, CURRENT_SEASON + 1))


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Filesystem locations read and written by pipeline stages."""
    data_dir: Path
    raw_games: Path
    raw_pbp_dir: Path
    features: Path

    @classmethod
    def from_data_dir(cls, data_dir: Path = DEFAULT_DATA_DIR) -> Self:
        """Derive the standard pipeline directory layout under ``data_dir``."""
        root = data_dir.expanduser().resolve()
        return cls(
            data_dir=root,
            raw_games=root / "raw" / "games.csv",
            raw_pbp_dir=root / "raw" / "pbp",
            features=root / "features.parquet",
        )

    def pbp_parquet(self, season: int) -> Path:
        """Return the local Parquet path for ``season``'s play-by-play data."""
        return self.raw_pbp_dir / f"play_by_play_{season}.parquet"


@dataclass(frozen=True, slots=True)
class FetchConfig:
    """Settings for the network fetch stage.

    With ``seasons`` unset, fetch downloads the current season plus any seasons
    missing locally.
    """
    games_url: str = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
    pbp_url_template: str = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
    seasons: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.seasons is not None:
            object.__setattr__(self, "seasons", tuple(sorted(set(self.seasons))))


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Settings for the build stage."""
    seasons: tuple[int, ...] = SEASONS
    lookback: int = 8
