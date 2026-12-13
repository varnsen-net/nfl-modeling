"""Tests for the ``nfl`` CLI entrypoint and config-override plumbing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nfl_modeling.cli import EXIT_OK, EXIT_STAGE_ERROR, main
from nfl_modeling.config import BuildConfig, FetchConfig, PathsConfig
from nfl_modeling.errors import StageError
from nfl_modeling.stages.fetch import FetchResult


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest


@dataclass
class StageRecorder:
    """Captures stage invocations without performing network or disk I/O."""

    fetch_calls: list[tuple[PathsConfig, FetchConfig]] = field(default_factory=list)
    build_calls: list[tuple[PathsConfig, BuildConfig]] = field(default_factory=list)

    def fetch(self, paths: PathsConfig, cfg: FetchConfig) -> FetchResult:
        self.fetch_calls.append((paths, cfg))
        return FetchResult(
            raw_games_path=paths.raw_games,
            raw_pbp_dir=paths.raw_pbp_dir,
            pbp_seasons_fetched=cfg.seasons or (),
        )

    def build(self, paths: PathsConfig, cfg: BuildConfig) -> None:
        self.build_calls.append((paths, cfg))


def run_cli(argv: Sequence[str], recorder: StageRecorder) -> int:
    return main(argv, fetch_fn=recorder.fetch, build_fn=recorder.build)


def test_omitted_flags_preserve_config_defaults_and_isolate_stages() -> None:
    default_paths = PathsConfig.from_data_dir()

    fetch_rec = StageRecorder()
    assert run_cli(["fetch"], fetch_rec) == EXIT_OK
    assert fetch_rec.fetch_calls == [(default_paths, FetchConfig())]
    assert fetch_rec.build_calls == []

    build_rec = StageRecorder()
    assert run_cli(["build"], build_rec) == EXIT_OK
    assert build_rec.build_calls == [(default_paths, BuildConfig())]
    assert build_rec.fetch_calls == []


def test_flags_override_target_config_fields(tmp_path: Path) -> None:
    recorder = StageRecorder()
    expected_paths = PathsConfig.from_data_dir(tmp_path)

    assert (
        run_cli(
            [
                "fetch",
                "--data-dir",
                str(tmp_path),
                "--games-url",
                "https://example.test/games.csv",
                "--pbp-url-template",
                "https://example.test/pbp_{season}.parquet",
                "--seasons",
                "2025",
                "2023",
                "2025",
            ],
            recorder,
        )
        == EXIT_OK
    )
    assert recorder.fetch_calls == [
        (
            expected_paths,
            FetchConfig(
                games_url="https://example.test/games.csv",
                pbp_url_template="https://example.test/pbp_{season}.parquet",
                seasons=(2023, 2025),
            ),
        )
    ]
    assert recorder.fetch_calls[0][1].seasons == (2023, 2025)

    assert run_cli(["build", "--data-dir", str(tmp_path)], recorder) == EXIT_OK
    assert recorder.build_calls == [(expected_paths, BuildConfig())]


def test_stage_error_returns_nonzero_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_fetch(paths: PathsConfig, cfg: FetchConfig) -> FetchResult:
        raise StageError(f"Failed to fetch {cfg.games_url}")

    exit_code = main(["fetch"], fetch_fn=failing_fetch)

    assert exit_code == EXIT_STAGE_ERROR
    err = capsys.readouterr().err
    assert "nfl: error:" in err
    assert "Failed to fetch" in err
