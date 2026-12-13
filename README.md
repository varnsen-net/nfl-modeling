# SWIFT (Sample-Weighted Inductive Football Transformer)

![SWIFT logo](https://i.imgur.com/IgZi9pt.png)

Welcome to the repo for SWIFT, a machine learning model designed to produce well-calibrated probabilities for NFL games.

Current status: I decided to redesign the pipeline from scratch. It was old and full of tech debt. The data stages work. The training stage is in progress.

## Getting started

Install the [uv package manager](https://docs.astral.sh/uv/getting-started/installation/), sync the environment, and invoke the `nfl` CLI:

```bash
uv sync
uv run nfl --help

# Run individual stages (flags override defaults in config.py):
uv run nfl fetch                               # schedule, current season, and any missing seasons
uv run nfl fetch --seasons 2019 2020           # or specific seasons, e.g. to pick up corrections
uv run nfl build                               # offline, from local files

# Run tests, static type checks, and lint:
uv run pytest
uv run mypy
uv run ruff check
```

## FAQ
**Q: Is your model any good?**

A: Probably not.

**Q: Your acronym doesn't make any sense.**

A: That's not a question.

**Q: How come you don't use efficiency metrics like EPA/WPA?**

A: Data leakage! These metrics are derived from all currently available NFL data and would give the model an unfair glimpse of the future.

## Current stages
```
fetch   download raw files
build   extract    what happened, for each team in each game
        features   what we knew going into each game, from each team's side
        matchups   one row per game -> features.parquet
```

## Future tasks
- Rebuild the training stage.
- Rebuild the prediction stage.
- Compare calibrations to Vegas lines in validation.
- Opponent adjustments. Use QLattice to engineer new QB rating feature
