
# Cricket Entropy Analysis — Project Documentation

| | |
|---|---|
| **Project** | Cricket Entropy Analysis |
| **Version** | 0.1.0 |
| **Status** | Phase 1 (statistical engine) complete · Phase 2 (video enrichment) working spike |
| **Repository** | `CricketEntrophyAnalysis` (local, single-machine deployment) |
| **Companion doc** | [TECHNICAL.md](TECHNICAL.md) — deep implementation reference |

**How to read this document.** It is split by audience. Part I (Business) explains
what the product does, for whom, and why, in plain language — no code. Part II
(Architecture) explains how the system is shaped and why those choices were made —
for engineers and technical reviewers. Part III (Technical) is the condensed
implementation reference — stack, schemas, interfaces, operations. A shared
[glossary](#glossary) translates the information-theory vocabulary.

---

# Part I — Business Documentation

## 1. Problem statement

Conventional cricket statistics (average, strike rate, economy) measure **how much** a
player produces, but not **how predictable** they are. Two batters with identical
strike rates can be entirely different opponents: one scores the same way against
everything; the other collapses against spin and feasts on pace. Coaching staff,
analysts, and broadcasters currently answer "where is this player exploitable?" with
manual video review and intuition.

This project answers it with measurement. It quantifies, from public ball-by-ball
data:

1. **Predictability** — how varied a batter's scoring responses are (entropy).
2. **Exploitability** — how much a batter's behavior *changes* with the situation:
   pace vs spin, specific bowling styles, innings phase (mutual information). A batter
   whose response depends heavily on the bowling type has a matchup lever an opposing
   captain can pull.
3. **Variety conceded** — how mixed the outcomes are off a bowler's bowling.
4. **Form trajectory** — how these signals evolve over a career, innings by innings.

## 2. Product description

A local web dashboard backed by an analytics API. Users can:

- **Explore the league** — a predictability-vs-effectiveness quadrant plots every
  qualified player (e.g. "high strike rate *and* hard to predict" is the elite
  quadrant); filter by format (T20/ODI/Test) and country.
- **Profile a player** — per-batter and per-bowler pages: conventional stats, entropy
  broken down by bowling kind/style/phase, a form timeline, and an automatically
  generated plain-language scouting report ("Scores unusually fast against spin…",
  "Falls too often at the death…").
- **Study matchups** — batter × bowling-style matrix and head-to-head records, each
  cell carrying sample size and a reliability flag so small-sample noise is never
  presented as signal.
- **Ingest broadcast video (Phase 2)** — drop a recorded broadcast file; the system
  automatically finds every delivery, identifies the match, links each ball to its
  official record, produces a reviewable clip per delivery, and extracts tactical
  tags (ball length/line, batter footwork, shot played) that feed back into the
  statistics above.

### What makes the reports trustworthy

Three product-level guarantees are built into the analytics, not left to the reader:

- **Small samples are flagged, never hidden.** Every number carries its sample size
  and a confidence interval; cells under 30 balls are visually greyed.
- **Claims are league-relative.** "Weak against short balls" means *worse than the
  league average in that same situation and format* — not worse than the player's own
  average, which mislabels normal death-overs risk-taking as weakness.
- **Formats are never mixed.** T20, ODI, and Test rhythms are analyzed separately.

## 3. Users and use cases

| User | Use case |
|---|---|
| Team analyst / coach | Pre-match opposition research: which bowling type or phase makes a target batter most predictable; bowling-change planning |
| Talent scout | Screen large player pools by predictability + effectiveness rather than raw averages; country-level rosters |
| Fantasy / betting analyst | Matchup-level edges (batter vs style, head-to-head) with honest uncertainty |
| Broadcaster / content creator | Narrative-ready facts with plain-language evidence sentences and per-delivery clips |
| Researcher | A clean, reproducible entropy pipeline over open data with documented estimators |

## 4. Data sources, licensing, and cost

| Source | What it provides | Terms |
|---|---|---|
| [Cricsheet](https://cricsheet.org/) | Ball-by-ball JSON for every major competition | Open Data (ODbL) — attribution + share-alike apply to redistributed data |
| [cricketdata](https://github.com/robjhyndman/cricketdata) R package (`player_meta`) | Batting hand, bowling style, country for 16k+ players | Open source; originally scraped from ESPNcricinfo. Chosen because direct Cricinfo scraping is blocked |
| User-supplied broadcast recordings | Phase 2 video enrichment | **User's responsibility.** The system processes local files only; nothing is downloaded from streaming services, and all processing (OCR, detection, the vision-language model) runs on-device — no footage or frames leave the machine |

**Operating cost: zero marginal.** No cloud services, no external APIs, no database
server, no per-seat licensing. The stack is entirely open-source and runs on a single
Apple-silicon machine (which the OCR and ML inference are tuned for).

## 5. Current status and delivery phases

| Phase | Scope | Status |
|---|---|---|
| **1 — Statistical engine** | Cricsheet ingestion, entropy/MI analytics, snapshots, API, dashboard, scouting reports | ✅ Complete (85 tests) |
| **2 — Video spike** | Broadcast → per-delivery clips: normalization, scoreboard OCR, match auto-identification, alignment; first vision tags (line/length, footwork, shot) | 🔶 Working spike — validated end-to-end incl. on synthetic broadcasts |
| **2b — Vision hardening** | Trained ball detection, crease-homography pitch mapping, better shot classification | Planned |
| **3 — Fusion at scale** | Video tags across whole competitions: true bowler delivery-mix entropy, sequence predictability (pattern bowlers), pitch-map heatmaps, clip drill-down from every chart | Planned — the schema and estimators for it already exist |

The key business consequence of Phase 3: today "bowler variety" is measured by the
outcomes conceded (an honest proxy, and labeled as such); with fused video tags it
becomes what coaches actually mean — the mix of deliveries bowled and whether the
sequence has exploitable patterns.

## 6. Risks and limitations

| Risk / limitation | Mitigation |
|---|---|
| Small-sample noise mistaken for insight | Reliability flags, confidence intervals, minimum-N thresholds, shrinkage in reports — enforced in the engine, not the UI |
| Player style metadata is incomplete/wrong upstream | Manual override file always wins; overrides survive re-ingestion |
| Scoreboard OCR is broadcast-dependent (overlay layout, fonts) | State-machine design tolerates misreads and gaps; every aligned delivery is validated against the official score (`align_conf`), so bad reads surface as low confidence rather than silent errors |
| OCR stage is macOS-only (Apple Vision) | Accepted for the current single-machine deployment; the OCR interface is one function and could be swapped (e.g. PaddleOCR) for portability |
| Vision tags (line/length, footwork, shot) are heuristic/zero-shot | Every tag carries a confidence; consumers filter on it; Phase 2b replaces heuristics with trained models |
| Single-machine, no auth | Appropriate for the current single-analyst deployment; see §10 scaling notes before any multi-user exposure |

---

# Part II — Architectural Documentation

## 7. Architecture at a glance

**Style:** local-first, file-centric analytics. Three processes — a read-only API, a
single background worker, and a dev frontend — coordinated **only through files on
disk**. No database server, no message broker beyond a SQLite-backed queue, no shared
in-process state.

### 7.1 Context view

```
┌─────────────┐   downloads (HTTPS)   ┌─────────────────────────────┐
│ Cricsheet   │──────────────────────▶│                             │
│ cricketdata │                       │   Cricket Entropy Analysis  │
└─────────────┘                       │   (single machine)          │
┌─────────────┐   local file upload   │                             │
│ Analyst     │──────────────────────▶│  browser dashboard :5173    │
│ (browser)   │◀──────────────────────│  API :8000                  │
└─────────────┘   charts, reports,    └──────────────┬──────────────┘
                  clips                              │ optional, localhost
                                          ┌──────────▼──────────┐
                                          │ Ollama (local VLM)  │
                                          └─────────────────────┘
```

### 7.2 Container view

```
             ┌───────────────────────────── data/ (the only shared state) ─────────┐
             │  cricsheet/parquet/*.parquet   analytics/*.parquet                  │
             │  videos/<id>/{status.json, ocr_states.json, deliveries.json,       │
             │               mezzanine.mp4, clips/, video_tags.parquet}   huey.db │
             └────▲──────────────────▲──────────────────────────▲─────────────────┘
                  │ writes           │ reads (own DuckDB)       │ writes
        ┌─────────┴────────┐  ┌──────┴──────────┐   ┌───────────┴────────────┐
        │ Huey worker (×1) │  │ FastAPI :8000   │   │ CLI jobs (make ingest, │
        │ ingest, snapshots│  │ read-only       │   │ snapshots, player_meta)│
        │ video pipeline   │  │ + /media static │   └────────────────────────┘
        └──────────────────┘  └──────┬──────────┘
                                     │ /api, /media (Vite proxy)
                              ┌──────┴──────────┐
                              │ React dashboard │
                              └─────────────────┘
```

Each process opens its **own in-memory DuckDB** and defines views over the Parquet
files at connect time. "Refresh" = write new files; readers see them on their next
query. The worker and API never share a connection, so there is no reader/writer lock
contention by construction.

### 7.3 Component view (backend)

| Layer | Components | Dependency rule |
|---|---|---|
| Analytical core | `entropy/estimators.py` | Pure numpy over count vectors; imports nothing above it |
| Metrics | `entropy/metrics.py`, `rolling.py`, `snapshots.py`, `analysis/report.py` | SQL count queries → estimators; whitelisted context columns |
| Data plane | `ingest/*`, `app/db/duck.py`, `config.py` | Producers write Parquet; duck.py defines the read views |
| Video plane | `video/*` (pipeline, ocr_state, alignment, vision, pose_tags, shot_vlm, store) | File-checkpointed stages; joins back via `delivery_id` only |
| Delivery | `app/api/*` (FastAPI routers), `worker/tasks.py` | Thin; no business logic in handlers |

### 7.4 Data view

The one integration contract across all phases is the **delivery row**, keyed by
`delivery_id = match_id:innings:over.ball`. Phase 1 fills the Cricsheet columns;
Phase 2 produces `video_tags.parquet` rows keyed by the same ID; the fused `deliveries`
DuckDB view joins them (plus both actors' style metadata) so every downstream metric,
report, and chart gains video-conditioned breakdowns with **zero schema migration** —
new tag columns appear as new whitelisted contexts.

### 7.5 Video pipeline as a checkpointed sequence

```
upload → normalize → OCR scoreboard → align to Cricsheet → cut clips → vision tags
          (mezzanine.mp4) (ocr_states.json)  (match auto-ID,      (clips/*)  (video_tags
                                              align_conf)                     .parquet)
```

Each stage writes its output file and is skipped on re-run if the file exists —
failure recovery and reprocessing (e.g. after correcting the match) come free from
idempotence. Stage progress is written atomically to `status.json`, which the API
polls; the browser never talks to the worker.

## 8. Architectural decisions

| # | Decision | Rationale | Trade-off accepted |
|---|---|---|---|
| AD-1 | **Parquet files + per-process in-memory DuckDB** instead of a database server | Zero ops, zero lock contention, trivially reproducible; refresh = write new files | No transactional writes; whole-file replacement granularity |
| AD-2 | **Read-only API; all writes via worker/CLI** | One writer per artifact; API restarts are always safe | Data freshness bounded by job cadence |
| AD-3 | **Single Huey consumer (SQLite queue)** | Serializes MPS-bound ML inference (must not run concurrently on one GPU); SQLite = no broker | Throughput capped at one heavy job at a time |
| AD-4 | **Delivery segmentation via scoreboard OCR state machine**, not video-content ML | Overlay is ground truth: replays freeze the counter (ignored by construction); each transition carries identity (over.ball) *and* outcome (score delta), making alignment self-validating | macOS-only OCR dependency; broadcast overlays must be legible |
| AD-5 | **Alignment validated against official records** (`align_conf` per delivery) | OCR errors surface as low confidence instead of silent misattribution; enables match auto-identification from the score sequence alone | A few extra checks per delivery (negligible) |
| AD-6 | **Fixed 7-class outcome alphabet, estimator per metric documented** (Miller-Madow marginals, Jeffreys-Dirichlet conditionals, plugin MI) | Cross-player comparability requires identical K; small matchup cells need bias correction/smoothing | More concepts for contributors than "just use MLE" |
| AD-7 | **League-normalized, shrunk report scoring** | Prevents the classic mislabeling of situational norms as personal weaknesses; √N shrinkage stops flukes outranking patterns | Requires ≥500-ball league norms per context |
| AD-8 | **All ML local and optional** (YOLO26 weights in-repo, VLM via local Ollama, graceful degradation to NULL tags) | Privacy (footage never leaves the machine), zero cost, pipeline never blocks on a missing model | Zero-shot/heuristic quality until Phase 2b |
| AD-9 | **Styles from cricketdata `.rda` + manual override CSV** | Direct Cricinfo scraping is blocked; overrides give a durable correction channel that survives re-ingestion | Upstream staleness possible |
| AD-10 | **Whitelisted context columns for SQL interpolation** | API-supplied grouping columns can't inject SQL; values are always bound parameters | New contexts require a one-line code change (intended) |

## 9. Quality attributes

| Attribute | How it is achieved |
|---|---|
| Correctness | Property-tested estimators; golden-fixture parser reconciliation; alignment validated ball-by-ball against official scores |
| Honesty of output | N, K, CI, and reliability on every metric; confidence on every vision tag; explicit "proxy" labeling of Phase-1 bowler entropy |
| Resilience | Idempotent, file-checkpointed pipeline stages; malformed match files skipped loudly; every optional dependency degrades gracefully (missing meta → empty typed view, missing Ollama → NULL tags, missing snapshots → 503 with remedy) |
| Performance | Per-player queries answer live in milliseconds (DuckDB over Parquet); league-wide aggregates precomputed as snapshots; heavy imports deferred so processes start fast |
| Privacy | Everything on-device, including OCR and the vision-language model |
| Reproducibility | Seeded bootstrap; `uv.lock`/`package-lock.json`; deterministic re-ingestion from source zips |

## 10. Scaling and evolution notes

The current shape is deliberately single-machine, single-analyst. If that changes, the
seams are already in place:

- **Multi-user / remote**: put the API behind auth and TLS; the read-only API +
  file-store split means the API tier is stateless and horizontally trivial.
- **Bigger data**: DuckDB over partitioned Parquet scales far beyond current volumes;
  the deliveries schema is already partitioned by competition file.
- **Portability off macOS**: swap `ocrmac` behind `_ocr_image()` (single function) for
  a cross-platform OCR engine.
- **More video throughput**: the per-video directory layout shards naturally; multiple
  workers are safe as long as GPU-bound stages stay serialized per device.

---

# Part III — Technical Reference

> Condensed. The full implementation walkthrough (algorithms, formulas, per-module
> detail) is in [TECHNICAL.md](TECHNICAL.md).

## 11. Technology stack

| Concern | Choice |
|---|---|
| Language / runtime | Python 3.12 (`uv`-managed), TypeScript |
| API | FastAPI + uvicorn, Pydantic v2 |
| Analytics store | DuckDB (in-memory, per process) over PyArrow-written Parquet |
| Numerics | numpy (estimators), pandas/pyarrow (I/O) |
| Jobs | Huey with SQLite backend, single consumer |
| Video | ffmpeg (normalize/clip), OpenCV, Ultralytics YOLO26 (detect/seg/pose), `ocrmac` (Apple Vision OCR), scenedetect, Ollama VLM (optional) |
| Frontend | React 19, Vite 8, Tailwind 4, ECharts 6, react-router 7, oxlint |
| Quality | pytest (85 tests), ruff (line 100, py312) |

## 12. Key data contracts

**Delivery row (Parquet, `deliveries/<competition>.parquet`)** — identity
(`delivery_id`, `match_id`), match context (`format`, `competition`, `season`,
`match_date`, `venue`, `gender`), position (`innings`, `over`, `ball_in_over`,
`phase`, `balls_faced_so_far`), actors (`batter_id`, `bowler_id`, `nonstriker_id`,
`batting_team`), outcome (`runs_batter/extras/total`, `extras_type`, `is_wide`,
`is_wicket`, `wicket_kind`, `dismissed_id`, `outcome_class`), provenance
(`source_mask`).

**Outcome alphabet** — `{dot,1,2,3,4,6,W}`; wides excluded (batter can't play the
ball), no-balls included, non-striker run-outs not a `W`, 5→`4`, 7+→`6`.

**Video tag row (`videos/<id>/video_tags.parquet`)** — `delivery_id`, `video_id`,
`length_bin` (yorker/full/good/short), `line_bin` (wide_off…wide_leg, hand-oriented),
`bounce_frac_len/width`, `ball_conf`, `footwork` (front/back/advance/static), `swing`
(defensive/rotating/attacking), `pose_conf`, `shot_type` (14 classes), `shot_conf`.
Deduplicated to one row per delivery by best `ball_conf` at view time.

**Metric cell (API JSON)** — `{value, value_norm, n, k, ci_lo, ci_hi, estimator,
reliable, counts}`; `reliable = n ≥ 30`.

**Video status (`status.json`)** — `state` (queued/processing/error/done),
`current_stage`, and per-stage `{state, pct, message}` for stages
`normalize, ocr, align, clips, vision`; written atomically (tmp + rename).

## 13. Interface summary

| Interface | Consumer | Shape |
|---|---|---|
| `GET /api/meta/summary` | dashboard home | dataset totals |
| `GET /api/players` (+`/quadrant`) | search, quadrant | snapshot rows; 503 until `make snapshots` |
| `GET /api/players/{id}/profile\|entropy\|report\|timeline` | profile pages | summaries, entropy profile by context, scouting report, form curve |
| `GET /api/matchups/matrix\|h2h` | matchup explorer | style matrix + MI; head-to-head cell |
| `POST /api/videos`, `POST /api/videos/{id}/reprocess` | video page | register/enqueue; re-run from align |
| `GET /api/videos[/{id}[/deliveries]]` | video page (polling) | status.json / aligned deliveries incl. clip paths |
| `GET /media/...` | video review | static clips + debug videos |
| Huey tasks | worker | `ingest_cricsheet`, `build_player_meta`, `refresh_snapshots`, `process_video` |

## 14. Operations runbook

```sh
# first-time setup
make sync                                      # uv sync + npm install
make ingest                                    # Cricsheet IPL → Parquet
uv run python -m backend.ingest.player_meta    # styles/hand metadata
make snapshots                                 # league-wide snapshots

# run (three terminals)
make api      # :8000        make worker      make web   # :5173

# video support
uv sync --extra video        # torch/ultralytics/opencv/ocrmac ; needs ffmpeg
# optional shot naming: run Ollama with a vision-capable gemma model

# verify
make test     # pytest        make lint       # ruff

# other competitions
uv run python -m backend.ingest.cricsheet --competition t20s   # any Cricsheet slug

# pipeline test without footage
uv run python scripts/make_synthetic_broadcast.py \
    backend/tests/fixtures/mini_match.json /tmp/synth.mp4
```

| Env var | Default | Purpose |
|---|---|---|
| `CRICKET_DATA_DIR` | `<repo>/data` | Root for all durable state |
| `CRICKET_VLM_MODEL` | auto-pick | Pin the Ollama shot-naming model |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |

**Common remedies** — search returns 503: run `make snapshots`. Wrong match attached
to a video: pick the correct match in the UI and reprocess (cached OCR is reused).
Wrong player style: add a row to `data/labels/player_meta_overrides.csv` and re-run
`player_meta`. Stuck video job: check worker logs; re-enqueueing resumes from the last
completed stage.

---

# Glossary

| Term | Plain-language meaning |
|---|---|
| **Entropy H(X)** | How unpredictable a player's ball-by-ball outcomes are, in bits. 0 = always the same result; the normalized form scales it to 0–1 (1 = all seven outcomes equally likely) |
| **Outcome alphabet** | The seven things a batter's ball can become: dot, 1, 2, 3, 4, 6, or wicket |
| **Conditional entropy H(X\|C)** | Unpredictability *once you know the situation* (e.g. that spin is bowling) |
| **Mutual information I(C;X)** | How many bits of a batter's behavior the situation explains. High MI = matchup-dependent = **exploitable** |
| **Miller-Madow / Dirichlet estimators** | Corrections that keep entropy honest on small samples, where the naive formula systematically underestimates variety |
| **Bootstrap CI** | The uncertainty band around a metric, from resampling the player's own data |
| **Reliability flag** | "This cell has at least 30 balls" — below that, the UI greys it out |
| **Snapshot** | Precomputed league-wide table so cross-player views load instantly |
| **Mezzanine** | The normalized 720p/25fps working copy of an uploaded broadcast |
| **Delivery event** | One ball detected from a scoreboard transition (score/over counter change) |
| **`align_conf`** | Fraction of validation checks an OCR-detected delivery passes against the official record (cumulative runs, wickets, run delta) |
| **Legal ball** | A delivery that isn't a wide/no-ball — the unit both the broadcast overlay and Cricsheet count, which is why alignment works |
| **Line / length bins** | Where the ball pitched: length = distance down the pitch (yorker/full/good/short); line = lateral position relative to the stumps |
| **Phase** | Innings segment with its own norms: powerplay/middle/death (T20, ODI), new/old ball (Tests) |
