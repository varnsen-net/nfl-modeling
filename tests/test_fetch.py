"""Tests for the network fetch stage (exercised strictly offline)."""

from __future__ import annotations

import io
from pathlib import Path

import polars as pl
import pytest
import requests

from nfl_modeling.config import CURRENT_SEASON, SEASONS, FetchConfig, PathsConfig
from nfl_modeling.errors import StageError
from nfl_modeling.stages.fetch import (
    FetchResult,
    fetch_url_bytes,
    run_fetch,
    write_bytes_atomic,
)


VALID_GAMES_CSV = (
    b"game_id,season,game_type,week,away_team,away_score,home_team,home_score,"
    b"result,location,away_rest,home_rest\n"
    b"2024_01_BAL_KC,2024,REG,1,BAL,20,KC,27,7,Home,7,7\n"
)


def pbp_parquet(season: int, *, rows: int = 2) -> bytes:
    plays = pl.DataFrame({
        "game_id": [f"{season}_01_BAL_KC"] * rows,
        "season": [season] * rows,
        "week": [1] * rows,
        "posteam": ["KC"] * rows,
        "home_team": ["KC"] * rows,
        "away_team": ["BAL"] * rows,
    })
    buffer = io.BytesIO()
    plays.write_parquet(buffer)
    return buffer.getvalue()


VALID_PARQUET_2024 = pbp_parquet(2024)
VALID_PARQUET_2025 = pbp_parquet(2025)


def no_season_column() -> bytes:
    buffer = io.BytesIO()
    pl.DataFrame({"game_id": ["2024_01_BAL_KC"]}).write_parquet(buffer)
    return buffer.getvalue()


def test_run_fetch_writes_games_and_season_parquets_offline(tmp_path: Path) -> None:
    paths = PathsConfig.from_data_dir(tmp_path)
    cfg = FetchConfig(
        games_url="https://example.test/games.csv",
        pbp_url_template="https://example.test/pbp_{season}.parquet",
        seasons=(2024, 2025),
    )
    games_with_bom = b"\xef\xbb\xbf" + VALID_GAMES_CSV
    payloads = {
        "https://example.test/games.csv": games_with_bom,
        "https://example.test/pbp_2024.parquet": VALID_PARQUET_2024,
        "https://example.test/pbp_2025.parquet": VALID_PARQUET_2025,
    }
    requested_urls: list[str] = []

    def fake_fetcher(url: str) -> bytes:
        requested_urls.append(url)
        return payloads[url]

    result: FetchResult = run_fetch(paths, cfg, fetcher=fake_fetcher)

    assert requested_urls == [
        "https://example.test/games.csv",
        "https://example.test/pbp_2024.parquet",
        "https://example.test/pbp_2025.parquet",
    ]
    assert paths.raw_games.read_bytes() == games_with_bom
    assert paths.pbp_parquet(2024).read_bytes() == VALID_PARQUET_2024
    assert paths.pbp_parquet(2025).read_bytes() == VALID_PARQUET_2025
    assert result == FetchResult(
        raw_games_path=paths.raw_games,
        raw_pbp_dir=paths.raw_pbp_dir,
        pbp_seasons_fetched=(2024, 2025),
    )


@pytest.mark.parametrize(
    "bad_games_payload",
    [
        b"",
        VALID_GAMES_CSV.splitlines(keepends=True)[0],  # the right header, but no games
        b"game_id,season,week,result\n2024_01_BAL_KC,2024,1,7\n",  # missing key columns
        b"<html><body>502 Bad Gateway</body></html>",
        VALID_GAMES_CSV.replace(b"KC", b"\xff\xfe"),  # not UTF-8
    ],
)
def test_invalid_games_payload_preserves_existing_file(
    tmp_path: Path,
    bad_games_payload: bytes,
) -> None:
    paths = PathsConfig.from_data_dir(tmp_path)
    cfg = FetchConfig(
        games_url="https://example.test/games.csv",
        pbp_url_template="https://example.test/pbp_{season}.parquet",
        seasons=(2024,),
    )
    paths.raw_games.parent.mkdir(parents=True, exist_ok=True)
    paths.raw_games.write_bytes(VALID_GAMES_CSV)

    pbp_requested = False

    def fake_fetcher(url: str) -> bytes:
        nonlocal pbp_requested
        if url != cfg.games_url:
            pbp_requested = True
        return bad_games_payload

    with pytest.raises((StageError, pl.exceptions.PolarsError)):
        run_fetch(paths, cfg, fetcher=fake_fetcher)

    assert paths.raw_games.read_bytes() == VALID_GAMES_CSV
    assert not pbp_requested
    assert list(paths.raw_games.parent.iterdir()) == [paths.raw_games]


@pytest.mark.parametrize(
    "bad_parquet_payload",
    [
        b"",
        b"<html>Rate limit exceeded</html>",
        VALID_PARQUET_2024[:-20],  # a real file, cut short
        no_season_column(),
        pbp_parquet(2024, rows=0),
        pbp_parquet(2023),  # a real file for the wrong season
    ],
)
def test_invalid_pbp_payload_preserves_existing_file(
    tmp_path: Path,
    bad_parquet_payload: bytes,
) -> None:
    paths = PathsConfig.from_data_dir(tmp_path)
    cfg = FetchConfig(
        games_url="https://example.test/games.csv",
        pbp_url_template="https://example.test/pbp_{season}.parquet",
        seasons=(2024,),
    )
    existing_pbp: Path = paths.pbp_parquet(2024)
    existing_pbp.parent.mkdir(parents=True, exist_ok=True)
    existing_pbp.write_bytes(VALID_PARQUET_2024)

    def fake_fetcher(url: str) -> bytes:
        if url == cfg.games_url:
            return VALID_GAMES_CSV
        return bad_parquet_payload

    with pytest.raises((StageError, pl.exceptions.PolarsError)):
        run_fetch(paths, cfg, fetcher=fake_fetcher)

    assert existing_pbp.read_bytes() == VALID_PARQUET_2024
    assert list(paths.raw_pbp_dir.iterdir()) == [existing_pbp]


def test_default_seasons_are_the_current_one_plus_any_missing_locally(tmp_path: Path) -> None:
    paths = PathsConfig.from_data_dir(tmp_path)
    paths.raw_pbp_dir.mkdir(parents=True)
    gap = SEASONS[1]
    for season in SEASONS:
        if season != gap:
            paths.pbp_parquet(season).write_bytes(b"already here")
    cfg = FetchConfig(
        games_url="https://example.test/games.csv",
        pbp_url_template="https://example.test/pbp_{season}.parquet",
    )
    requested_urls: list[str] = []

    def fake_fetcher(url: str) -> bytes:
        requested_urls.append(url)
        if url == cfg.games_url:
            return VALID_GAMES_CSV
        season = int(url.removesuffix(".parquet").rsplit("_", 1)[1])
        return pbp_parquet(season)

    result: FetchResult = run_fetch(paths, cfg, fetcher=fake_fetcher)

    assert result.pbp_seasons_fetched == (gap, CURRENT_SEASON)
    assert requested_urls[1:] == [
        f"https://example.test/pbp_{gap}.parquet",
        f"https://example.test/pbp_{CURRENT_SEASON}.parquet",
    ]


def test_interrupted_write_keeps_the_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "games.csv"
    target.write_bytes(VALID_GAMES_CSV)

    def write_half_then_fail(self: Path, data: bytes) -> int:
        with self.open("wb") as file:
            file.write(data[: len(data) // 2])
        raise OSError("simulated full disk")

    monkeypatch.setattr(Path, "write_bytes", write_half_then_fail)

    with pytest.raises(OSError, match="simulated full disk"):
        write_bytes_atomic(target, b"new-content-that-failed")

    assert target.read_bytes() == VALID_GAMES_CSV


def test_fetch_url_bytes_wraps_http_status_and_network_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://example.test/games.csv"

    def return_404(
        requested_url: str,
        *,
        timeout: float | tuple[float, float],
    ) -> requests.Response:
        resp = requests.Response()
        resp.status_code = 404
        resp.url = requested_url
        return resp

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", return_404)
        with pytest.raises(StageError, match="404"):
            fetch_url_bytes(session, url)

    def raise_connection_error(
        requested_url: str,
        *,
        timeout: float | tuple[float, float],
    ) -> requests.Response:
        raise requests.ConnectionError("connection reset")

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", raise_connection_error)
        with pytest.raises(StageError, match="connection reset"):
            fetch_url_bytes(session, url)
