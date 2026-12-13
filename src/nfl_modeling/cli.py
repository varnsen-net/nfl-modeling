"""Command-line entrypoint for individual ``nfl`` modeling stages.

CLI flags act strictly as overrides on top of ``nfl_modeling.config``: when an
option is omitted, the corresponding dataclass default in ``config.py`` is used.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from nfl_modeling.config import (
    CURRENT_SEASON,
    FIRST_SEASON,
    BuildConfig,
    FetchConfig,
    PathsConfig,
)
from nfl_modeling.errors import StageError
from nfl_modeling.stages.build import run_build
from nfl_modeling.stages.fetch import run_fetch


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from nfl_modeling.stages.fetch import FetchResult


EXIT_OK = 0
EXIT_STAGE_ERROR = 1

# `type` aliases are evaluated lazily, so their names can be type-only imports.
type FetchStageFn = Callable[[PathsConfig, FetchConfig], FetchResult]
type BuildStageFn = Callable[[PathsConfig, BuildConfig], None]


def add_common_options(parser: argparse.ArgumentParser) -> None:
    """Add CLI options common to all stages."""
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override root data directory from config.py.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``nfl`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="nfl",
        description=(
            "NFL game outcome modeling stages. "
            "Unset options default to values in nfl_modeling.config."
        ),
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # nfl fetch
    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch nflverse game schedules and play-by-play Parquet data (uses network).",
        allow_abbrev=False
    )
    add_common_options(fetch_parser)
    fetch_parser.add_argument(
        "--games-url",
        default=None,
        help="Override raw NFL schedule/outcomes CSV URL.",
    )
    fetch_parser.add_argument(
        "--pbp-url-template",
        default=None,
        help="Override nflverse play-by-play Parquet URL template (must contain '{season}').",
    )
    fetch_parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        metavar="SEASON",
        default=None,
        help=f"Seasons to fetch (default: {CURRENT_SEASON} plus any of {FIRST_SEASON}..{CURRENT_SEASON} missing locally).",
    )

    # nfl build
    build_cmd = subparsers.add_parser(
        "build",
        help="Build the feature table from local raw files (offline).",
        allow_abbrev=False
    )
    add_common_options(build_cmd)

    return parser


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")


def resolve_paths(data_dir: Path | None) -> PathsConfig:
    if data_dir is None:
        return PathsConfig.from_data_dir()
    return PathsConfig.from_data_dir(data_dir)


def resolve_fetch_config(args: argparse.Namespace) -> FetchConfig:
    """Resolve fetch stage config from CLI args."""
    overrides: dict[str, Any] = {}
    if args.games_url is not None:
        overrides["games_url"] = args.games_url
    if args.pbp_url_template is not None:
        overrides["pbp_url_template"] = args.pbp_url_template
    if args.seasons is not None:
        overrides["seasons"] = tuple(args.seasons)
    cfg = FetchConfig(**overrides)
    return cfg


def main(
    argv: Sequence[str] | None = None,
    *,
    fetch_fn: FetchStageFn = run_fetch,
    build_fn: BuildStageFn = run_build,
) -> int:
    """Parse CLI arguments, apply overrides to default stage configs, and run the stage."""
    parser: argparse.ArgumentParser = build_parser()
    args: argparse.Namespace = parser.parse_args(argv)
    configure_logging(args.verbose)

    paths: PathsConfig = resolve_paths(args.data_dir)

    try:
        if args.command == "fetch":
            fetch_fn(paths, resolve_fetch_config(args))
        elif args.command == "build":
            build_fn(paths, BuildConfig())
    except StageError as err:
        print(f"nfl: error: {err}", file=sys.stderr)
        return EXIT_STAGE_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
