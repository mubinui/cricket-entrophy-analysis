# Cricket Entropy Analysis — Technical Documentation

Cricket player profiling via information theory: how predictable a batter's response is
to different bowling styles and match contexts, how much variety a bowler produces, and
how both evolve over time. Phase 1 works entirely from [Cricsheet](https://cricsheet.org/)
ball-by-ball data; Phase 2 enriches deliveries with tags extracted from recorded
broadcast video (delivery boundaries, line/length, footwork, shot type).

- [1. System overview](#1-system-overview)
- [2. Repository layout](#2-repository-layout)
- [3. Storage model](#3-storage-model)
- [4. Data ingestion](#4-data-ingestion)
- [5. The entropy engine](#5-the-entropy-engine)
- [6. Strengths & weaknesses reports](#6-strengths--weaknesses-reports)
- [7. HTTP API reference](#7-http-api-reference)
- [8. Video pipeline (Phase 2)](#8-video-pipeline-phase-2)
- [9. Background worker](#9-background-worker)
- [10. Frontend](#10-frontend)
- [11. Testing](#11-testing)
- [12. Development workflow](#12-development-workflow)
- [13. Design decisions and invariants](#13-design-decisions-and-invariants)
- [14. Roadmap](#14-roadmap)

---

## 1. System overview

```
                 ┌────────────────────────────────────────────────────┐
Cricsheet JSON ──┤ backend/ingest/cricsheet.py                        │
(zip download)   │   → Parquet: deliveries / matches / players        │
                 │                                                    │
player_meta.rda ─┤ backend/ingest/player_meta.py                     │
(cricketdata R)  │   → Parquet: player_meta (hand, style, pace/spin)  │
                 │                                                    │
broadcast .mp4 ──┤ backend/video/pipeline.py (via Huey worker)        │
                 │   → per-video dir: clips + video_tags.parquet      │
                 └───────────────┬────────────────────────────────────┘
                                 │  all durable state = files
                                 ▼
                 ┌────────────────────────────────────────────────────┐
                 │ In-memory DuckDB views (backend/app/db/duck.py)    │
                 │   deliveries = raw ⋈ player_meta ⋈ video_tags      │
                 └───────┬──────────────────────────┬─────────────────┘
                         │                          │
        backend/entropy/* (numpy, pure      backend/entropy/snapshots.py
        functions on count vectors)         (materialized league-wide Parquet)
                         │                          │
                         ▼                          ▼
                 ┌────────────────────────────────────────────────────┐
                 │ FastAPI  backend/app/  (read-only, :8000)          │
                 │   /api/meta /api/players /api/matchups /api/videos │
                 │   /media (static clips)                            │
                 └───────────────────────┬────────────────────────────┘
                                         │ Vite dev proxy
                                         ▼
                 React 19 + ECharts dashboard  frontend/  (:5173)
```

Three processes, none of which share a database handle:

| Process | Entry point | Role |
|---|---|---|
| API | `uvicorn backend.app.main:app` | Read-only analytics over DuckDB views |
| Worker | `huey_consumer backend.worker.tasks.huey -w 1` | Ingest, snapshot refresh, video processing |
| Frontend dev server | `vite` | Dashboard; proxies `/api` and `/media` to :8000 |

## 2. Repository layout

```
backend/
  config.py                 filesystem layout; CRICKET_DATA_DIR override
  ingest/
    cricsheet.py            Cricsheet JSON → Parquet (deliveries/matches/players)
    phases.py               format canonicalization + innings-phase derivation
    player_meta.py          cricketdata .rda → player_meta.parquet (hand, style, kind)
  entropy/
    estimators.py           analytical core: entropy estimators, MI, bootstrap CIs
    metrics.py              DuckDB ↔ estimator bridge; named per-player metrics
    rolling.py              trailing-window form curves
    snapshots.py            league-wide precomputed snapshots (Parquet)
  analysis/
    report.py               league-normalized strengths/weaknesses generator
  app/
    main.py                 FastAPI app assembly, CORS, /media static mount
    db/duck.py              in-memory DuckDB view definitions
    api/                    routers: meta, players, matchups, videos (+ deps.py)
  video/
    ingest.py               ffmpeg normalization (720p/25fps mezzanine) + clip cutting
    segmentation/ocr_state.py  scoreboard OCR state machine (delivery boundaries)
    alignment.py            OCR events ⋈ Cricsheet records, self-validating
    pipeline.py             stage orchestration: normalize→ocr→align→clips→vision
    vision.py               pitch segmentation, ball tracking, line/length bins
    pose_tags.py            YOLO-pose footwork/swing tagging
    shot_vlm.py             zero-shot shot naming via local Ollama VLM
    debug_clip.py/debug_viz.py  annotated evidence clips
    store.py                per-video file registry + status.json protocol
  worker/tasks.py           Huey task definitions (SQLite-backed queue)
  tests/                    pytest suite + fixtures/mini_match.json
frontend/
  src/api/client.ts         typed fetch client for /api
  src/pages/                Home, BatterProfile, BowlerProfile, MatchupExplorer,
                            VideoIngest, CountryPlayers
  src/components/           PlayerSearch, ReportCard, StatTile, charts/*
scripts/
  make_synthetic_broadcast.py  render a fake broadcast (scoreboard overlay) from a
                               fixture match — end-to-end pipeline test without footage
  vision_debug.py              standalone vision-stage debugging
models/                     YOLO26 weights (detect / seg / pose), ~nano size
data/                       gitignored; all durable state (see §3)
```

## 3. Storage model

**Everything durable is a file** — Parquet for tabular data, JSON for video-pipeline
state. There is no database server. Every process opens its **own in-memory DuckDB**
([duck.py](../backend/app/db/duck.py)) with `read_parquet` views over the files, so the
API, the worker, and ad-hoc notebooks never contend for locks. Refreshing data means
writing new Parquet files; views pick them up on the next query.

Layout under `data/` (override root with `CRICKET_DATA_DIR`):

```
data/
  cricsheet/raw/                 downloaded zips + player_meta.rda
  cricsheet/parquet/
    deliveries/<slug>.parquet    one file per competition
    matches/<slug>.parquet
    players/<slug>.parquet       {player_id, name} registry
    player_meta.parquet          styles from cricketdata
  analytics/
    snapshots_batters.parquet    league-wide precomputed entropy
    snapshots_bowlers.parquet
  labels/player_meta_overrides.csv   manual style corrections (always win)
  videos/<video_id>/             per-video working dir (see §8)
  huey.db                        worker queue (SQLite)
```

Key views created per connection:

- `deliveries_raw`, `matches`, `players` — direct Parquet scans.
- `player_meta` — styles table, or a typed empty view if not yet built.
- `video_tags` — union of every `videos/*/video_tags.parquet`, tolerant of files
  written before newer columns existed (missing columns are NULL-typed). Rows are keyed
  by `(video_id, innings, over, ball_legal)` with `delivery_id` as the *optional*
  Cricsheet join key; deduplication is one row per `delivery_id` (best `ball_conf`)
  for aligned rows, falling back to the composite key so unaligned rows never collapse
  into one NULL partition.
- `video_events` — union of every `videos/*/video_events.parquet` (the Parquet twin of
  `deliveries.json`): per-delivery outcomes with provenance (`outcome_source` =
  `cricsheet` when alignment validated, `ocr` when the outcome came from the scoreboard
  delta alone).
- `video_deliveries` — video-native analytical view: `video_events` fused with
  `video_tags` on the composite key. This works **whether or not the match exists in
  Cricsheet** — the foundation for profiling young players who have no recorded
  ball-by-ball history.
- `deliveries` — **the fused analytical view**: `deliveries_raw` LEFT JOINed with the
  batter's hand, the bowler's style/kind, and any video-derived tags. All entropy
  queries run against this view.

## 4. Data ingestion

### 4.1 Cricsheet → Parquet ([cricsheet.py](../backend/ingest/cricsheet.py))

`python -m backend.ingest.cricsheet --competition ipl` (any Cricsheet slug: `t20s`,
`odis`, …) downloads `https://cricsheet.org/downloads/<slug>_json.zip` and parses every
match into a fused delivery-event schema. Malformed files are skipped loudly, never
aborting the batch. Deliveries are streamed to Parquet in batches of 500 matches.

Each delivery row carries: `delivery_id` (`match_id:innings:over.ball`), match context
(format, competition, season, date, venue, gender), position (innings, over,
ball_in_over, derived `phase`, `balls_faced_so_far`), actors (batter/bowler/non-striker
IDs from the Cricsheet registry), runs breakdown, extras, wicket details, and the
derived `outcome_class`. A `source_mask` bit marks provenance (1 = Cricsheet); video
enrichment columns intentionally do **not** live here — they join later on
`delivery_id`.

**The outcome alphabet** `{dot, 1, 2, 3, 4, 6, W}` (K = 7) is the response space for
all batter entropy:

- Wides map to `None` and are excluded (the batter cannot play the ball); no-balls
  count.
- `W` only when the **striker** is out to a ball-related dismissal ("retired" kinds are
  excluded, and a run-out of the non-striker is not a `W` for the striker).
- Rare 5s fold to `4`, 7+ to `6` (nearest class by run value).

**Phases** ([phases.py](../backend/ingest/phases.py)), 0-based overs per Cricsheet
convention: T20 → powerplay (<6) / middle (<15) / death; ODI → powerplay (<10) /
middle (<40) / death; Test → new_ball / middle / old_ball cycling on `over % 80` as an
80-over new-ball proxy. `match_type` is canonicalized (IT20→T20, ODM→ODI, MDM→Test).

### 4.2 Player metadata ([player_meta.py](../backend/ingest/player_meta.py))

Cricsheet carries no player styles, so pace/spin conditioning needs an external source:
the `player_meta` dataset bundled with the
[cricketdata](https://github.com/robjhyndman/cricketdata) R package (16k+ players keyed
by `cricsheet_id`, scraped from ESPNcricinfo), read directly from the `.rda` via the
`rdata` package. Processing:

- `normalize_style` — lowercase, hyphens→spaces, first entry of comma-separated
  multi-style lists ("Right-arm Fast-medium" ≡ "right arm fast medium").
- `classify_bowler_kind` — regex classification into `pace`/`spin`; spin patterns
  (break/spin/orthodox/chinaman/googly/slow) checked first.
- `batting_hand` — R/L from the batting-style text.
- Manual overrides from `data/labels/player_meta_overrides.csv`
  (columns `player_id, batting_hand, bowling_style`) always win, and rows for players
  absent upstream are appended.

## 5. The entropy engine

### 5.1 Estimators ([estimators.py](../backend/entropy/estimators.py))

Pure numpy functions over **count vectors** (one entry per category, zero-count
categories included — alphabet size K = `len(counts)` drives smoothing and
normalization and must be identical across players for comparability). All values in
**bits**.

| Function | What it computes |
|---|---|
| `entropy(counts, estimator)` | Shannon H(X); estimators `plugin`, `miller_madow`, `dirichlet` |
| `normalized(h, k)` | H / log₂(K) ∈ [0, 1]; 0 = fully predictable, 1 = uniform |
| `conditional_entropy(table)` | H(X\|C) from an (n_contexts × K) contingency table, weighted by empirical context frequency |
| `mutual_information(table)` | I(C; X) = H(X) − H(X\|C), clipped at 0 |
| `markov_entropy_rate(T)` | H(D_t \| D_{t−1}) from a (K × K) transition matrix (Phase 3) |
| `bootstrap_ci(counts)` | Percentile bootstrap CI (multinomial resampling, seeded/deterministic) |
| `metric_result(counts)` | Reporting bundle: value, normalized value, N, K, CI, estimator |

Estimator choice is deliberate ([metrics.py](../backend/entropy/metrics.py)):

- **Plugin (MLE)** is negatively biased on small samples — used only where exact
  non-negativity matters (MI).
- **Miller-Madow** adds the first-order bias correction `(m−1)/(2N ln 2)` — default
  for **marginal** profile entropy (`MARGINAL_ESTIMATOR`).
- **Dirichlet smoothing** with Jeffreys prior (α = 0.5) — default for **conditional**
  cells (`CONDITIONAL_ESTIMATOR`) because matchup cells are often tiny (N < 30) and
  smoothing stabilizes rows with unobserved categories.

### 5.2 Named metrics ([metrics.py](../backend/entropy/metrics.py))

Bridges DuckDB count queries and the estimators. Context columns are **whitelisted** in
`CONTEXTS` (they arrive from API query params and are interpolated into SQL):
`bowler_kind`, `bowler_style`, `batter_hand`, `phase`, `season`, `format`,
`competition`, plus video-derived `length_bin`, `line_bin`, `footwork`, `swing`,
`shot_type` (NULL until footage is processed). Each context declares which role it
makes sense for (batter/bowler/both).

`entropy_profile(con, player_id, role, by)` returns the marginal entropy cell, one cell
per context value, H(X|C), and I(C; X) — each cell carrying counts, CI, and a
`reliable` flag (`N ≥ MIN_RELIABLE_N = 30`; the UI greys unreliable cells).
`batting_summary` / `bowling_summary` provide conventional stats (strike rate, average,
economy) with legal-ball accounting (wides and no-balls excluded from balls bowled;
run-outs not credited as bowler wickets).

### 5.3 Form curves ([rolling.py](../backend/entropy/rolling.py))

Trailing-window entropy (default window = 120 balls ≈ 3–5 T20 innings), evaluated
**once per innings** so the curve steps at match cadence rather than jittering per
ball. Each point carries the window's entropy (Miller-Madow), normalized value, N, and
the window strike rate for effectiveness overlay.

### 5.4 Snapshots ([snapshots.py](../backend/entropy/snapshots.py))

Per-player pages compute live (milliseconds), but cross-player views (the
predictability-vs-effectiveness quadrant, search enrichment) need every player at once
— that is worth materializing. `python -m backend.entropy.snapshots` writes
`snapshots_batters.parquet` / `snapshots_bowlers.parquet` with, per (player, format):
balls, conventional stats, Miller-Madow entropy + bootstrap CI (500 resamples), and for
batters `mi_vs_kind` = I(pace/spin; outcome). Constraints: `MIN_BALLS = 60`, and
snapshots are computed **per format** — mixing T20/ODI/Test scoring rhythms would blend
into a meaningless number. Phase-1 bowler entropy is the **outcome mix conceded** — an
honest proxy until video-derived delivery-mix entropy arrives.

## 6. Strengths & weaknesses reports

[report.py](../backend/analysis/report.py) generates plain-language scouting sentences,
**league-normalized**: for each context (bowling kind/style, phase; plus video-derived
length/line/footwork/shot once footage exists) the player's strike rate and dismissal
rate are compared against the league norm *for that same situation and format* — never
against the player's own average. That's what stops "scores fast but occasionally gets
out at the death" from being mislabeled a weakness; every claim means "unusually
good/bad **for that situation**".

Scoring: `raw = sr_rel − 0.8·out_rel` for batters (inverted for bowlers), thresholded
at `MIN_EFFECT = 0.10`, shrunk by `√(N/(N+200))` so a 40-ball fluke can't outrank a
900-ball pattern. Only the player's dominant format is analyzed; cells need
`N ≥ 30` and league norms need `N ≥ 500` (cached per process). Output includes an
`includes_video_evidence` flag when any surfaced claim rests on video-derived context.

## 7. HTTP API reference

FastAPI app in [main.py](../backend/app/main.py); one in-memory DuckDB per process
(lifespan-managed), request handlers use cursors off it via the `db` dependency. CORS
allows the Vite dev origin. All endpoints are read-only except the video ones.

| Method & path | Purpose |
|---|---|
| `GET /api/meta/summary` | Dataset totals: matches, deliveries, players, date range, competitions |
| `GET /api/players` | Snapshot-backed search: `q`, `role`, `format`, `country`, `min_balls`, `limit`; 503 until snapshots are built |
| `GET /api/players/quadrant` | Predictability-vs-effectiveness scatter data (`min_balls` ≥ 500 default) |
| `GET /api/players/{id}/profile` | Bio + batting/bowling conventional summaries |
| `GET /api/players/{id}/entropy` | `entropy_profile` for `role` conditioned on `by` (whitelisted contexts; 422 otherwise) |
| `GET /api/players/{id}/report` | League-normalized strengths/weaknesses |
| `GET /api/players/{id}/timeline` | Rolling form curve (`window` 30–600) |
| `GET /api/matchups/matrix?batter_id=` | Batter vs every bowling style: cells + exploitability MI |
| `GET /api/matchups/h2h?batter_id=&bowler_id=` | Head-to-head cell with runs/SR/dismissals/matches |
| `POST /api/videos` | Upload broadcast video (multipart; optional `match_id`); registers + enqueues processing |
| `GET /api/videos` / `GET /api/videos/{id}` | List all videos / poll one `status.json` |
| `GET /api/videos/{id}/deliveries` | Aligned per-delivery records incl. clip paths |
| `POST /api/videos/{id}/reprocess` | Re-run alignment onward (e.g. after picking the right match); cached stages reused |
| `GET /api/videos/matches/search` | Match picker search over teams/venue/season |
| `GET /media/...` | Static mount of `data/videos/` (clips, debug videos) |

## 8. Video pipeline (Phase 2)

Requires `uv sync --extra video`, ffmpeg on PATH, and the Huey worker running. The
pipeline ([pipeline.py](../backend/video/pipeline.py)) runs five stages per video; each
stage **checkpoints its output as a file** in `data/videos/<video_id>/` and is skipped
on re-run if the output exists, so a failed run resumes where it stopped. Progress
lands in `status.json` (written atomically via tmp-file + rename;
[store.py](../backend/video/store.py)), which the API polls.

```
data/videos/<video_id>/
  source.mp4          original upload
  mezzanine.mp4       normalized 720p/25fps H.264 working copy
  status.json         stage-level progress {normalize, ocr, align, clips, vision}
  ocr_states.json     stage output: delivery events from the scoreboard
  deliveries.json     final per-delivery records (aligned or scoreboard-only)
  video_events.parquet  Parquet twin of deliveries.json (video_events view)
  clips/i<inn>-<over>.<ball>.mp4
  debug/…             annotated pose/ball evidence videos
  video_tags.parquet  per-delivery tags joined into the deliveries view
```

### 8.1 Normalize ([ingest.py](../backend/video/ingest.py))

ffmpeg transcode to 720p/25fps H.264, audio stripped. A fixed frame rate makes every
downstream timestamp calculation trivial; 720p is plenty for scoreboard OCR while
keeping decode fast.

### 8.2 Scoreboard OCR — the load-bearing element ([ocr_state.py](../backend/video/segmentation/ocr_state.py))

Broadcast overlays always show the cumulative score and the over counter. The bottom
24% strip of the frame is OCR'd at 2 fps with **Apple Vision** (via `ocrmac` —
macOS-only), and regexes tolerant of glued overlay text extract `runs/wkts` and
`over.ball` (auto-detecting broadcasters who print wickets-first, since wickets ≤ 10).
Readings are **debounced** (a state must be confirmed by two consecutive identical
samples), then transitions become `DeliveryEvent`s:

- Ball counter +1 with plausible deltas (runs ≤ 8, wickets ≤ 1) → one completed
  delivery, identified by the *new* counter value.
- Score moved but ball counter didn't → wide/no-ball (`is_extra_only`), because the
  displayed counter counts **legal balls only**.
- Negative deltas (innings change or misread) and counter jumps (OCR gaps) produce no
  event; alignment tolerates holes.
- **Replays freeze the counter, so they are ignored by construction** — this is what
  makes scoreboard-state segmentation far more robust than pure-vision approaches, and
  each transition carries its own identity (over.ball) and outcome (score delta).

### 8.3 Align ([alignment.py](../backend/video/alignment.py))

The join key is the **legal-ball index within an innings** — the overlay counter counts
exactly what Cricsheet does minus wides/no-balls. Each OCR event is matched to the
Cricsheet record at that index and validated on three checks: cumulative runs equal,
cumulative wickets equal, and OCR runs-delta ≥ record's `runs_total` (tolerating a
preceding extra folded into the event). `align_conf` = fraction of checks passed;
downstream consumers filter on it and the review UI sorts doubtful ones first.

- `align_mixed` resolves innings **per event**: highlights reels interleave innings,
  and over.ball alone is ambiguous (each innings has its own 5.3) but the cumulative
  score is not — each event is assigned to whichever innings' timeline validates best.
- `guess_match` auto-identifies the match when the user didn't pick one: up to 20
  sampled events are checked against every candidate innings' `(legal_after →
  cum_runs)` map in one window-function query; the best match wins if it validates on
  at least half the sample.
- **No-match fallback (video-native outcomes)** — when no Cricsheet match is
  identified (age-group / domestic footage is mostly not covered), deliveries are
  *not* discarded: `ocr_outcome_class` maps the scoreboard deltas to the same
  `{dot,1,2,3,4,6,W}` alphabet (wicket delta wins; 5 → "4", 7+ → "6"), `infer_innings`
  detects innings from hard scoreboard resets, and rows are marked
  `outcome_source="ocr"` so downstream consumers can weigh the two known
  approximations: the score delta includes byes/leg-byes, and a non-striker run out is
  indistinguishable from a striker wicket. Measured on real highlights footage the
  OCR-only outcomes agree with Cricsheet truth on ≥ 90% of deliveries.

### 8.4 Clips

One reviewable clip per delivery, cut from 10 s before to 3 s after the score change
(the scoreboard updates *after* the ball, so the clip reaches back to the delivery).
Served at `/media/<video_id>/clips/...`.

### 8.5 Vision enrichment

Per delivery, the pipeline locates the actual bowling-camera frame and derives tags.
Every result carries a confidence; downstream consumers filter on it.

- **Bowling-view search** ([vision.py](../backend/video/vision.py)) — highlight
  packages cut between angles, so the midpoint of a delivery window is often a replay
  or celebration. Frames are sampled at 0.5 s steps and the frame with the largest
  detected pitch box wins. Pitch segmentation is **adaptive/relative**: the pitch is
  brighter and less saturated than the surrounding grass, so thresholds key off each
  frame's median S/V rather than absolute bounds that don't generalize across
  broadcasts.
- **Ball tracking → line/length** — candidates from frame differencing (small
  fast-moving blob) merged with YOLO26 "sports ball" detections (with a YOLO26-seg
  person mask suppressing player-motion false positives), greedily linked into the
  longest velocity-consistent trajectory (≥ 6 points to trust). The bounce is the point
  of maximum direction change; its position within the pitch box maps to length bins
  (`yorker`/`full`/`good`/`short` by fraction of pitch length from the batter's end)
  and five line bins oriented by the batter's hand (a right-hander's off side is
  screen-left).
- **Footwork & swing** ([pose_tags.py](../backend/video/pose_tags.py)) — YOLO26-pose
  tracks the striker (the person at the top of the pitch strip) across the delivery
  window. Footwork (`front`/`back`/`advance`/`static`) comes from ankle travel along
  the pitch axis in **torso-heights** (scale-invariant); swing
  (`defensive`/`rotating`/`attacking`) from peak wrist speed per frame. Each tag can
  render a plain-language evidence sentence.
- **Shot naming** ([shot_vlm.py](../backend/video/shot_vlm.py)) — a local multimodal
  model via **Ollama** classifies the shot zero-shot from 4 keyframes around ball
  contact into 14 classes (drives, cut, pull, hook, sweeps, flick, slog, block, leave,
  "no shot visible"). Model preference: `$CRICKET_VLM_MODEL` > gemma4:12b > … > any
  gemma with vision; if Ollama is unreachable it degrades to `None` tags and **never
  blocks the pipeline**. Everything stays on-device.
- **Debug clips** ([debug_clip.py](../backend/video/debug_clip.py)) — an annotated
  video per delivery showing the tracked pose and ball trajectory the tags were derived
  from; only emitted when a genuine bowling view was located.

Tags for **every** delivery — aligned or not — are written to `video_tags.parquet`,
keyed by `(video_id, innings, over, ball_legal)`. The fused `deliveries` view joins
aligned tags on `delivery_id` (video contexts light up in entropy profiles and reports
with zero further plumbing); unaligned tags stay queryable through `video_deliveries`.

### 8.6 Testing without footage

`scripts/make_synthetic_broadcast.py backend/tests/fixtures/mini_match.json /tmp/synth.mp4`
renders a synthetic broadcast (scoreboard overlay driven by a fixture match) so the
OCR→align→clips path can be exercised end-to-end without recorded video.

## 9. Background worker

[tasks.py](../backend/worker/tasks.py): a single Huey consumer (`SqliteHuey` at
`data/huey.db`, run with `-w 1`) serializes all heavy work — `ingest_cricsheet` (which
chains `refresh_snapshots`), `build_player_meta`, `refresh_snapshots`, and
`process_video`. Single-consumer is a deliberate constraint: MPS-bound video inference
must never run twice concurrently on one machine. Task bodies import their modules
lazily so the queue starts fast.

## 10. Frontend

React 19 + TypeScript + Vite + Tailwind 4 + ECharts 6, linted with oxlint. The dev
server proxies `/api` and `/media` to :8000 ([vite.config.ts](../frontend/vite.config.ts)).
[client.ts](../frontend/src/api/client.ts) is a small typed fetch client mirroring the
API's response shapes (`MetricCell`, `EntropyProfile`, `TimelinePoint`, …).

Routes ([App.tsx](../frontend/src/App.tsx)):

| Route | Page | Content |
|---|---|---|
| `/` | Home | Dataset summary + predictability-vs-effectiveness quadrant |
| `/batter/:id`, `/bowler/:id` | Profiles | Stats, entropy cells by context, MI, form timeline, report card |
| `/matchups` | MatchupExplorer | Batter × bowling-style matrix, head-to-head |
| `/videos` | VideoIngest | Upload, per-stage progress, match picker, per-delivery clip review |
| `/country/:country` | CountryPlayers | Country roster (nav pin: Bangladesh) |

Chart components (`Quadrant`, `EntropyCells`, `OutcomeStacked`, `Timeline`) wrap
ECharts; `MetricCell.reliable` drives the greyed-out treatment of N < 30 cells.

## 11. Testing

`make test` runs the pytest suite in `backend/tests/` (85 collected tests):

- `test_entropy.py` — estimator correctness: golden values, property tests
  (normalization bounds, MI non-negativity), CI determinism.
- `test_ingest.py` — parser reconciliation against `fixtures/mini_match.json`
  (outcome-alphabet edge cases: wides, no-balls, non-striker run-outs, 5s/7s).
- `test_video_pipeline.py` — OCR state machine and alignment logic (debounce, extras,
  innings splits, mixed-innings resolution, match guessing).
- `test_vision.py`, `test_shot_vlm.py` — pitch segmentation and VLM plumbing (parsing,
  model pick, graceful degradation).

## 12. Development workflow

Prereqs: Python 3.12 (managed by `uv`), Node, ffmpeg (video), macOS for the OCR stage
(Apple Vision via `ocrmac`) and MPS inference; optional Ollama for shot naming.

```sh
make sync         # uv sync + npm install
make ingest       # download + parse Cricsheet IPL → Parquet
uv run python -m backend.ingest.player_meta   # styles/hand metadata
make snapshots    # precompute league-wide entropy snapshots
make api          # FastAPI on :8000 (--reload)
make worker       # Huey consumer (needed for uploads/refresh; -w 1)
make web          # Vite dev server on :5173
make test         # pytest
make lint         # ruff check backend
uv sync --extra video   # torch/ultralytics/opencv/ocrmac for Phase 2
```

Configuration is environment-variable based, no config files:

| Variable | Default | Effect |
|---|---|---|
| `CRICKET_DATA_DIR` | `<repo>/data` | Root of all durable state |
| `CRICKET_VLM_MODEL` | auto-pick | Force a specific Ollama model for shot naming |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |

Python style: ruff, line length 100, target py312. Heavy imports (torch, ultralytics,
rdata, ocrmac) are deferred inside functions so the API and queue start fast and Phase 1
works without the video extra installed.

## 13. Design decisions and invariants

1. **Files over servers.** Parquet + per-process in-memory DuckDB means no migrations,
   no lock contention, and "refresh = write new files". The video pipeline follows the
   same philosophy with JSON checkpoints and atomic status writes.
2. **Fixed alphabet, explicit estimators.** K = 7 everywhere; estimator choice is
   documented per metric (Miller-Madow marginals, Dirichlet conditionals, plugin MI)
   and every reported number carries N, K, a bootstrap CI, and a reliability flag.
   Never trust tiny samples: N < 30 cells are flagged, snapshots require 60 balls,
   league norms require 500.
3. **Per-format everything.** Snapshots, reports, and search are format-scoped; T20,
   ODI, and Test scoring rhythms are never pooled.
4. **League-relative claims.** Strengths/weaknesses compare against the league norm for
   the same situation, with √N shrinkage — not against the player's own average.
5. **Scoreboard state as ground truth.** Delivery segmentation reads the overlay
   instead of classifying video content; replays are ignored by construction and every
   event is self-validating against Cricsheet (`align_conf`).
6. **Graceful degradation.** Missing player_meta → typed empty view; missing video
   extra/models/Ollama → NULL tags, pipeline continues; missing snapshots → explicit
   503 with the fix (`make snapshots`).
7. **SQL injection discipline.** Context columns interpolated into SQL are whitelisted
   in `metrics.CONTEXTS`; all values are bound parameters.
8. **Serialized heavy compute.** One worker consumer; MPS inference never runs
   concurrently.

## 14. Roadmap

- **Phase 2b** — trained ball detection + bounce-point line/length via crease
  homography (replacing the color-segmentation heuristic), pose-based footwork
  refinement, dedicated shot classification.
- **Phase 3 — fusion** — video tags joined onto delivery rows at scale unlock true
  bowler delivery-mix entropy, first-order Markov sequence predictability
  (`markov_entropy_rate` is already implemented), pitch-map heatmaps, and per-delivery
  clip drill-down from every chart.
