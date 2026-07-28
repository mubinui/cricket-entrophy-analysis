# Cricket Entropy Analysis

[![CI](https://github.com/mubinui/cricket-entrophy-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mubinui/cricket-entrophy-analysis/actions/workflows/ci.yml)
[![Demo deploy](https://github.com/mubinui/cricket-entrophy-analysis/actions/workflows/demo-pages.yml/badge.svg?branch=demo-frontend)](https://github.com/mubinui/cricket-entrophy-analysis/actions/workflows/demo-pages.yml)
[![Release](https://img.shields.io/github/v/release/mubinui/cricket-entrophy-analysis?color=0b6b4f)](https://github.com/mubinui/cricket-entrophy-analysis/releases/latest)
[![Python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)

Industry-grade cricket player profiling via **entropy analysis**: how predictable is a
batter's response to different bowling styles and match contexts, how much variety a
bowler produces, and how both evolve over time. Built on
[Cricsheet](https://cricsheet.org/) ball-by-ball data (ODbL), with a broadcast-video
enrichment pipeline (shot type, footwork, line/length) arriving in Phase 2.

**[Live demo →](https://mubinui.github.io/cricket-entrophy-analysis/)** — a static
snapshot of real output (no backend attached), built from the `demo-frontend` branch.

## What the metrics mean

- **Outcome entropy** `H(X)` over the batter-response alphabet `{dot,1,2,3,4,6,W}`,
  in bits, normalized by `log2(7)`. 0 = fully predictable, 1 = uniform.
- **Conditional entropy / mutual information** `I(context; outcome)` — how many bits
  of a batter's response are explained by knowing the bowling kind, style, or phase.
  Higher MI = more matchup-dependent = more exploitable.
- **Form curves** — trailing-120-ball entropy evaluated per innings.
- Estimators: plugin (MLE), **Miller-Madow** bias-corrected (marginals), and
  **Dirichlet-smoothed** with Jeffreys prior (small conditional cells), all with
  bootstrap CIs. Cells with N < 30 are shown greyed — never trust tiny samples.

## Quickstart

```sh
make sync        # uv sync + npm install
make ingest      # download + parse Cricsheet IPL into Parquet
uv run python -m backend.ingest.player_meta   # batting hand / bowling styles
make snapshots   # precompute league-wide entropy snapshots
make api         # FastAPI on :8000
make web         # Vite dev server on :5173 (proxies /api)
make test        # 85 tests: golden fixtures, property tests, parser reconciliation
```

Open http://localhost:5173 — Overview (dataset + predictability-vs-effectiveness
quadrant), batter/bowler profiles, and the matchup explorer.

## Docker

```sh
docker compose up --build     # dashboard on http://localhost:8082
```

Three services: `api` (FastAPI on :8000), `worker` (Huey consumer), and `web`
(production Vite build behind nginx, which proxies `/api` and `/media` to the
API so the browser stays same-origin). Set `WEB_PORT` to move the dashboard off
8082.

`data/` is bind-mounted rather than baked into the image — it holds ~800 MB of
Parquet, DuckDB and match video, and it is where `huey.db` lives, which is how
the worker picks up jobs the API enqueues. Populate it on the host first
(`make ingest && make snapshots`) — the API builds its DuckDB views during
startup, so it exits rather than starting empty if the Parquet files are
missing. `models/` is mounted read-only for the YOLO weights.

**Scoreboard OCR does not run in Docker.** It goes through `ocrmac`, which binds
Apple's Vision framework and exists only on macOS, so the image installs the
base dependency set without the `video` extra. The import is lazy, so the API
and worker start and serve normally — only the OCR stage of video ingestion is
unavailable. Run video ingestion on a macOS host with `make api` / `make worker`.

## Architecture

```
Cricsheet JSON ──ingest──▶ Parquet (deliveries/matches/players)
player_meta.rda ─────────▶ Parquet (styles, pace/spin)          } DuckDB views
                           Parquet (entropy snapshots)          } (in-memory,
                                                                  per process)
FastAPI (read-only) ◀── entropy engine (numpy, pure functions on count vectors)
React + ECharts dashboard ◀── /api
Huey worker (SQLite) — background ingest/refresh; will own MPS video inference
```

Everything durable is Parquet; every process opens its own in-memory DuckDB over the
files, so there is no database server and no lock contention.

- `backend/entropy/estimators.py` — the analytical core (documented, property-tested)
- `backend/ingest/cricsheet.py` — JSON → fused delivery-event schema
- `backend/entropy/metrics.py` / `rolling.py` / `snapshots.py` — named metrics
- `backend/app/` — FastAPI (players, entropy, timeline, matchups, meta)
- `frontend/src/` — React 19 + Vite + Tailwind + ECharts

## Data notes

- Wides are excluded from the batter-response alphabet (the batter cannot play the
  ball); no-balls are included. Run-outs of the non-striker are not a "W" for the
  striker. Rare 5s fold to "4", 7+ to "6".
- Cricsheet has no bowling styles; they come from the
  [cricketdata](https://github.com/robjhyndman/cricketdata) `player_meta` dataset
  (16k players), normalized ("right-arm fast-medium" ≡ "right arm fast medium"),
  with manual overrides in `data/labels/player_meta_overrides.csv`.
- Phase-1 bowler entropy is the **outcome mix conceded** — an honest proxy. True
  delivery-mix entropy (line/length, sequence predictability) requires the video
  pipeline.

## Video analysis (Phase 2)

Requires `uv sync --extra video` and ffmpeg, plus the Huey worker running
(`make worker`). Then on the **Video** page: drop a recorded broadcast .mp4 (or
.mov/.mkv). The pipeline runs in the background:

1. **Normalize** — 720p/25fps working copy (ffmpeg)
2. **Scoreboard OCR** — Apple Vision reads the overlay at 2 fps; score/over
   transitions mark delivery boundaries (replays freeze the counter, so they
   are ignored by construction; a score change without a ball-counter change
   is a wide/no-ball)
3. **Align** — each delivery is matched to the Cricsheet record by legal-ball
   index and validated against the cumulative score (`align_conf`); if you
   didn't pick a match, the scoreboard sequence identifies it automatically
4. **Clips** — one reviewable clip per delivery, served at `/media/...`

Per delivery you get: over.ball, batter, bowler, outcome (from the aligned
record), OCR-verified confidence, and the clip. Test the whole pipeline
without broadcast footage:

```sh
uv run python scripts/make_synthetic_broadcast.py \
    backend/tests/fixtures/mini_match.json /tmp/synth.mp4
```

## Roadmap

- **Phase 2b**: YOLO11 ball detection + bounce-point line/length via crease
  homography; YOLO11-pose footwork; CricShot10 shot classification.
- **Phase 3 — fusion**: video tags joined onto delivery rows by
  `(match_id, innings, over, ball)`; unlocks bowler delivery-mix entropy, Markov
  sequence predictability, pitch-map heatmaps, per-delivery clip drill-down.

See the full plan in the project planning docs; ingestion of other competitions works
today: `uv run python -m backend.ingest.cricsheet --competition t20s` (any Cricsheet
slug).
