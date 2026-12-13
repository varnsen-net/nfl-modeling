"""Tests for extraction from small synthetic raw files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from nfl_modeling.config import PathsConfig
from nfl_modeling.errors import StageError
from nfl_modeling.extract import extract_all
from nfl_modeling.extract.plays import read_plays


if TYPE_CHECKING:
    from pathlib import Path

    from nfl_modeling.contracts import ExtractedTables


# 2004: the Rams are STL in the schedule but LA in play-by-play, and in our output.
# Week 2 is at a neutral site, with SF listed as home.
GAMES_CSV = """\
game_id,season,game_type,week,away_team,away_score,home_team,home_score,result,location,away_rest,home_rest
2004_01_ARI_STL,2004,REG,1,ARI,10,STL,17,7,Home,7,7
2004_02_STL_SF,2004,REG,2,STL,24,SF,14,-10,Neutral,7,6
2004_03_SF_ARI,2004,REG,3,SF,,ARI,,,Home,7,7
2005_01_ARI_SF,2005,REG,1,ARI,,SF,,,Home,7,7
"""


def pass_play(
    game_id: str, posteam: str, home: str, away: str, yards: float, *, sack: bool = False
) -> dict[str, object]:
    return {
        "game_id": game_id,
        "posteam": posteam,
        "home_team": home,
        "away_team": away,
        "pass_attempt": 1.0,
        "sack": 1.0 if sack else 0.0,
        "yards_gained": yards,
    }


def run_play(game_id: str, posteam: str, home: str, away: str) -> dict[str, object]:
    return pass_play(game_id, posteam, home, away, 5.0) | {"pass_attempt": 0.0}


VALID_PLAYS = [
    pass_play("2004_01_ARI_STL", "LA", "LA", "ARI", 20.0),
    pass_play("2004_01_ARI_STL", "LA", "LA", "ARI", -7.0, sack=True),
    run_play("2004_01_ARI_STL", "LA", "LA", "ARI"),
    pass_play("2004_01_ARI_STL", "ARI", "LA", "ARI", 8.0),
    pass_play("2004_02_STL_SF", "LA", "SF", "LA", 12.0),
    pass_play("2004_02_STL_SF", "SF", "SF", "LA", 3.0),
]


def write_raw(tmp_path: Path, plays: list[dict[str, object]]) -> PathsConfig:
    paths = PathsConfig.from_data_dir(tmp_path)
    paths.raw_pbp_dir.mkdir(parents=True)
    paths.raw_games.write_text(GAMES_CSV)
    pl.DataFrame(plays).write_parquet(paths.pbp_parquet(2004))
    return paths


def test_extract_matches_pbp_by_franchise_and_nets_sacks(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, VALID_PLAYS)

    tables: ExtractedTables = extract_all(paths, seasons=(2004,))

    assert tables.schedule["neutral_site"].to_list() == [False, True, False]
    assert tables.schedule.select("home_team", "away_team").rows() == [
        ("LA", "ARI"), ("SF", "LA"), ("ARI", "SF"),
    ]
    rams = (
        tables.team_games.filter(pl.col("team") == "LA")
        .sort("week")
        .select("week", "opponent", "home_field", "points_for", "points_against",
                "rest_days", "pass_attempts", "net_pass_yards")
        .rows()
    )
    assert rams == [
        (1, "ARI", 1, 17, 10, 7, 2, 13),
        (2, "SF", 0, 24, 14, 7, 1, 12),
    ]
    niners_neutral: pl.DataFrame = tables.team_games.filter(pl.col("team") == "SF", pl.col("week") == 2)
    # Listed home at a neutral site: not at home, but still gets SF's rest and passing.
    assert niners_neutral.select(
        "home_field", "rest_days", "pass_attempts", "net_pass_yards"
    ).row(0) == (0, 6, 1, 3)
    upcoming: pl.DataFrame = tables.team_games.filter(pl.col("week") == 3)
    assert upcoming.height == 2
    assert upcoming["points_for"].is_null().all()
    assert upcoming["pass_attempts"].is_null().all()


def test_extract_ignores_games_outside_seasons(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, VALID_PLAYS)  # games.csv has a 2005 game; no 2005 pbp file

    tables: ExtractedTables = extract_all(paths, seasons=(2004,))

    assert tables.schedule["season"].unique().to_list() == [2004]
    assert tables.team_games["season"].unique().to_list() == [2004]


def test_posteam_not_in_the_game_raises(tmp_path: Path) -> None:
    plays = VALID_PLAYS + [pass_play("2004_02_STL_SF", "KC", "SF", "LA", 5.0)]
    paths: PathsConfig = write_raw(tmp_path, plays)

    with pytest.raises(StageError, match="no schedule entry"):
        extract_all(paths, seasons=(2004,))


def test_pass_play_without_posteam_raises(tmp_path: Path) -> None:
    plays = VALID_PLAYS + [pass_play("2004_02_STL_SF", None, "SF", "LA", 5.0)]  # type: ignore[arg-type]
    paths: PathsConfig = write_raw(tmp_path, plays)

    with pytest.raises(StageError, match="no schedule entry"):
        extract_all(paths, seasons=(2004,))


def test_unknown_location_raises(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, VALID_PLAYS)
    paths.raw_games.write_text(GAMES_CSV.replace("Neutral", "Away"))

    with pytest.raises(pl.exceptions.InvalidOperationError, match="incomplete mapping"):
        extract_all(paths, seasons=(2004,))


def test_side_with_no_counted_plays_is_missing_rather_than_zero(tmp_path: Path) -> None:
    plays = [p for p in VALID_PLAYS if p["posteam"] != "SF"]
    # A kickoff, say: SF has a play in the file, but not one any flag counts.
    plays.append(pass_play("2004_02_STL_SF", "SF", "SF", "LA", 0.0) | {"pass_attempt": 0.0})
    paths: PathsConfig = write_raw(tmp_path, plays)

    with pytest.raises(StageError, match="missing facts"):
        extract_all(paths, seasons=(2004,))


def test_read_plays_removes_model_derived_columns_only(tmp_path: Path) -> None:
    banned = [
        "epa", "qb_epa", "wp", "home_wp_post", "wpa", "td_prob", "cpoe", "xyac_mean_yardage",
    ]
    # series_success and spread_line look a bit like banned columns, but aren't.
    allowed = ["yards_gained", "pass_attempt", "series_success", "spread_line", "air_yards"]
    path = tmp_path / "plays.parquet"
    pl.DataFrame({col: [1.0] for col in banned + allowed}).write_parquet(path)

    plays: pl.LazyFrame = read_plays([path])

    assert plays.collect_schema().names() == allowed
