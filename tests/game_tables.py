"""Small hand-built tables shared by the contract, feature, and matchup tests."""

from __future__ import annotations

import polars as pl

from nfl_modeling.contracts import ExtractedTables


# (game_id, season, week, home, away, home_score, away_score, neutral_site)
# Out of order on purpose, like games.csv, so nothing can rely on row order.
GAMES = [
    ("2024_02_B_A", 2024, 2, "A", "B", 14, 7, True),
    ("2023_17_A_B", 2023, 17, "B", "A", 30, 0, False),
    ("2024_01_A_B", 2024, 1, "B", "A", 10, 20, False),
    ("2024_04_B_A", 2024, 4, "A", "B", None, None, False),
    ("2024_03_A_B", 2024, 3, "B", "A", None, None, False),
]
# (game_id, team) -> (plays_on_offense, net_yards_offense)
OFFENSE = {
    ("2023_17_A_B", "A"): (40, 100), ("2023_17_A_B", "B"): (30, 300),
    ("2024_01_A_B", "A"): (20, 200), ("2024_01_A_B", "B"): (40, 200),
    ("2024_02_B_A", "A"): (30, 150), ("2024_02_B_A", "B"): (20, 160),
}
REST_DAYS = {"A": 10, "B": 7}
# Short enough that the 2023 game drops out of the window by 2024 week 3.
LOOKBACK = 2
SCHEDULE_SCHEMA = {
    "game_id": pl.String, "season": pl.Int64, "week": pl.Int64, "game_type": pl.String,
    "home_team": pl.String, "away_team": pl.String, "home_score": pl.Int64,
    "away_score": pl.Int64, "neutral_site": pl.Boolean,
}
TEAM_GAMES_SCHEMA = {
    "game_id": pl.String, "season": pl.Int64, "week": pl.Int64, "team": pl.String,
    "opponent": pl.String, "home_field": pl.Int8, "points_for": pl.Int64,
    "points_against": pl.Int64, "rest_days": pl.Int64, "plays_on_offense": pl.Int64,
    "net_yards_offense": pl.Int64,
}


def make_tables() -> ExtractedTables:
    schedule = pl.DataFrame(
        [(g, s, w, "REG", h, a, hs, as_, n) for g, s, w, h, a, hs, as_, n in GAMES],
        schema=SCHEDULE_SCHEMA,
        orient="row",
    )
    rows = []
    for game_id, season, week, home, away, hs, as_, neutral in GAMES:
        venue = 0 if neutral else 1
        for team, opp, home_field, pf, pa in ((home, away, venue, hs, as_), (away, home, -venue, as_, hs)):
            plays, yds = OFFENSE.get((game_id, team), (None, None))
            rows.append((game_id, season, week, team, opp, home_field, pf, pa, REST_DAYS[team], plays, yds))
    team_games = pl.DataFrame(rows, schema=TEAM_GAMES_SCHEMA, orient="row")
    return ExtractedTables(schedule=schedule, team_games=team_games)
