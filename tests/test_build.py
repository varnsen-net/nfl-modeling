"""End-to-end tests of the build stage on tiny raw files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from nfl_modeling.config import BuildConfig, PathsConfig
from nfl_modeling.contracts import Matchups
from nfl_modeling.errors import StageError
from nfl_modeling.stages.build import run_build


if TYPE_CHECKING:
    from pathlib import Path


# Week 1 is played (play-by-play present); week 2 is upcoming.
GAMES_CSV = """\
game_id,season,game_type,week,away_team,away_score,home_team,home_score,result,location,away_rest,home_rest
2024_01_KC_BAL,2024,REG,1,KC,20,BAL,27,7,Home,7,7
2024_02_BAL_KC,2024,REG,2,BAL,,KC,,,Home,7,10
"""

PLAYS = [
    {"game_id": "2024_01_KC_BAL", "posteam": "BAL", "home_team": "BAL", "away_team": "KC",
     "play_type": "pass", "two_point_attempt": 0.0, "yards_gained": 15.0},
    {"game_id": "2024_01_KC_BAL", "posteam": "KC", "home_team": "BAL", "away_team": "KC",
     "play_type": "run", "two_point_attempt": 0.0, "yards_gained": 9.0},
]


def write_raw(tmp_path: Path, plays: list[dict[str, object]]) -> PathsConfig:
    paths = PathsConfig.from_data_dir(tmp_path)
    paths.raw_pbp_dir.mkdir(parents=True)
    paths.raw_games.write_text(GAMES_CSV)
    pl.DataFrame(plays).write_parquet(paths.pbp_parquet(2024))
    return paths


def test_run_build_writes_one_row_per_game(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, PLAYS)

    # One played game, so a one-game window is the only one that sees anything.
    run_build(paths, BuildConfig(seasons=(2024,), lookback=1))

    # What build writes still satisfies the contract when read back.
    games: pl.DataFrame = Matchups(pl.read_parquet(paths.features)).games
    assert games["game_id"].to_list() == ["2024_01_KC_BAL", "2024_02_BAL_KC"]
    week2 = games.row(1, named=True)
    # Week 2 sees week 1's results: KC 9 yards on 1 play, BAL 15 on 1.
    assert (week2["obj_team"], week2["nypp_net"], week2["rest_net"]) == ("KC", 9.0 - 15.0, 3)
    assert week2["obj_margin"] is None
    # Nothing left behind by the write.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["features.parquet", "raw"]


def test_failed_build_keeps_the_previous_features(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, PLAYS[:1])  # KC has no plays in a played game
    paths.features.write_bytes(b"from the last good build")

    with pytest.raises(StageError, match="missing facts"):
        run_build(paths, BuildConfig(seasons=(2024,)))

    assert paths.features.read_bytes() == b"from the last good build"
