"""Tests for extraction from small synthetic raw files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from nfl_modeling.config import PathsConfig
from nfl_modeling.errors import StageError
from nfl_modeling.extract import extract_all
from nfl_modeling.extract.plays import enrich_plays, read_plays, team_game_stats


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


def play(
    game_id: str,
    posteam: str | None,
    home: str,
    away: str,
    play_type: str | None,
    yards: float,
    *,
    two_point: bool = False,
) -> dict[str, object]:
    """One play-by-play row, with only the columns extraction reads."""
    return {
        "game_id": game_id,
        "posteam": posteam,
        "home_team": home,
        "away_team": away,
        "play_type": play_type,
        "two_point_attempt": 1.0 if two_point else 0.0,
        "yards_gained": yards,
    }


VALID_PLAYS = [
    play("2004_01_ARI_STL", "LA", "LA", "ARI", "pass", 20.0),
    play("2004_01_ARI_STL", "LA", "LA", "ARI", "pass", -7.0),  # a sack
    play("2004_01_ARI_STL", "LA", "LA", "ARI", "run", 5.0),
    play("2004_01_ARI_STL", "ARI", "LA", "ARI", "pass", 8.0),
    play("2004_02_STL_SF", "LA", "SF", "LA", "pass", 12.0),
    play("2004_02_STL_SF", "SF", "SF", "LA", "pass", 3.0),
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
                "rest_days", "plays_on_offense", "net_yards_offense")
        .rows()
    )
    assert rams == [
        (1, "ARI", 1, 17, 10, 7, 3, 18),
        (2, "SF", 0, 24, 14, 7, 1, 12),
    ]
    niners_neutral: pl.DataFrame = tables.team_games.filter(pl.col("team") == "SF", pl.col("week") == 2)
    # Listed home at a neutral site: not at home, but still gets SF's rest and offense.
    assert niners_neutral.select(
        "home_field", "rest_days", "plays_on_offense", "net_yards_offense"
    ).row(0) == (0, 6, 1, 3)
    upcoming: pl.DataFrame = tables.team_games.filter(pl.col("week") == 3)
    assert upcoming.height == 2
    assert upcoming["points_for"].is_null().all()
    assert upcoming["plays_on_offense"].is_null().all()


def test_offense_counts_sacks_and_scrambles_but_not_kneels_spikes_or_extras() -> None:
    """Which plays count, as nflverse tags them in every season we use.

    Scrambles are tagged ``run``, with ``pass_attempt`` 0, so a pass flag would
    miss them. Kneels and spikes have their own play types. A two-point try is
    tagged ``pass`` or ``run``. Penalties that cancel a play are ``no_play`` with
    zero yards, and rows like timeouts have no play type or possession at all.
    """
    game = ("2004_01_ARI_STL", "LA", "LA", "ARI")
    plays = pl.LazyFrame([
        play(*game, "pass", 20.0),
        play(*game, "pass", -7.0),  # a sack
        play(*game, "run", 9.0),  # a scramble
        play(*game, "qb_kneel", -1.0),
        play(*game, "qb_spike", 0.0),
        play(*game, "pass", 2.0, two_point=True),
        play(*game, "run", 2.0, two_point=True),
        play(*game, "no_play", 0.0),
        play(*game, "punt", 0.0),
        {"game_id": "2004_01_ARI_STL", "posteam": None, "home_team": "LA", "away_team": "ARI",
         "play_type": None, "two_point_attempt": None, "yards_gained": None},
    ])

    stats: pl.DataFrame = team_game_stats(enrich_plays(plays))

    assert stats.select("team", "plays_on_offense", "net_yards_offense").rows() == [("LA", 3, 22)]


def test_extract_ignores_games_outside_seasons(tmp_path: Path) -> None:
    paths: PathsConfig = write_raw(tmp_path, VALID_PLAYS)  # games.csv has a 2005 game; no 2005 pbp file

    tables: ExtractedTables = extract_all(paths, seasons=(2004,))

    assert tables.schedule["season"].unique().to_list() == [2004]
    assert tables.team_games["season"].unique().to_list() == [2004]


def test_posteam_not_in_the_game_raises(tmp_path: Path) -> None:
    plays = VALID_PLAYS + [play("2004_02_STL_SF", "KC", "SF", "LA", "pass", 5.0)]
    paths: PathsConfig = write_raw(tmp_path, plays)

    with pytest.raises(StageError, match="no schedule entry"):
        extract_all(paths, seasons=(2004,))


def test_offensive_play_without_posteam_raises(tmp_path: Path) -> None:
    plays = VALID_PLAYS + [play("2004_02_STL_SF", None, "SF", "LA", "pass", 5.0)]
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
    # SF has a play in the file, but not one any flag counts.
    plays.append(play("2004_02_STL_SF", "SF", "SF", "LA", "kickoff", 0.0))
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
