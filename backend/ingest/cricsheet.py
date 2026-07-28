"""Cricsheet JSON -> Parquet ingestion.

Downloads a competition zip (e.g. ipl_json.zip), parses every match into the
fused delivery-event schema, and writes Parquet files that DuckDB queries
directly. Video enrichment columns are intentionally absent here; they join
later on delivery_id.

Usage:
    python -m backend.ingest.cricsheet --competition ipl
    python -m backend.ingest.cricsheet --competition ipl --skip-download
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path

import httpx
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from backend import config
from backend.ingest.phases import canonical_format, derive_phase

OUTCOME_CLASSES = ["dot", "1", "2", "3", "4", "6", "W"]

# Dismissals that are NOT an outcome of the ball bowled
NON_BALL_DISMISSALS = {"retired hurt", "retired not out", "retired out"}

DELIVERY_SCHEMA = pa.schema(
    [
        ("delivery_id", pa.string()),
        ("match_id", pa.string()),
        ("source_mask", pa.int8()),
        ("format", pa.string()),
        ("competition", pa.string()),
        ("season", pa.string()),
        ("match_date", pa.date32()),
        ("venue", pa.string()),
        ("gender", pa.string()),
        ("innings", pa.int8()),
        ("over", pa.int16()),
        ("ball_in_over", pa.int8()),
        ("phase", pa.string()),
        ("balls_faced_so_far", pa.int16()),
        ("batter_id", pa.string()),
        ("bowler_id", pa.string()),
        ("nonstriker_id", pa.string()),
        ("batting_team", pa.string()),
        ("runs_batter", pa.int8()),
        ("runs_extras", pa.int8()),
        ("runs_total", pa.int8()),
        ("extras_type", pa.string()),
        ("is_wide", pa.bool_()),
        ("is_wicket", pa.bool_()),
        ("wicket_kind", pa.string()),
        ("dismissed_id", pa.string()),
        ("outcome_class", pa.string()),
    ]
)

MATCH_SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("format", pa.string()),
        ("competition", pa.string()),
        ("season", pa.string()),
        ("match_date", pa.date32()),
        ("venue", pa.string()),
        ("city", pa.string()),
        ("gender", pa.string()),
        ("teams", pa.string()),
        ("winner", pa.string()),
    ]
)

PLAYER_SCHEMA = pa.schema(
    [
        ("player_id", pa.string()),
        ("name", pa.string()),
    ]
)


def outcome_class(runs_batter: int, is_wide: bool, striker_out: bool) -> str | None:
    """Map a delivery to the batter-response alphabet {dot,1,2,3,4,6,W}.

    Wides return None (the batter cannot play the ball); no-balls count.
    Rare 5s fold into "4"-adjacent territory conservatively: 5 -> "3" would
    distort boundaries, so anything >= 5 that isn't 6 maps to the nearest
    class by run value (5 -> "4", 7+ -> "6").
    """
    if is_wide:
        return None
    if striker_out:
        return "W"
    if runs_batter in (0, 1, 2, 3, 4, 6):
        return "dot" if runs_batter == 0 else str(runs_batter)
    return "4" if runs_batter == 5 else "6"


def parse_match(match_id: str, raw: bytes) -> tuple[list[dict], dict, dict[str, str]]:
    """Parse one Cricsheet JSON match.

    Returns (delivery_rows, match_row, {player_id: name}).
    """
    doc = orjson.loads(raw)
    info = doc["info"]
    registry = info.get("registry", {}).get("people", {})
    fmt = canonical_format(info.get("match_type", ""))
    event = info.get("event", {})
    competition = event.get("name") if isinstance(event, dict) else str(event)
    season = str(info.get("season", ""))
    dates = info.get("dates", [])
    match_date = None
    if dates:
        try:
            match_date = date.fromisoformat(str(dates[0]))
        except ValueError:
            pass
    venue = info.get("venue")
    gender = info.get("gender")

    def pid(name: str | None) -> str | None:
        if name is None:
            return None
        return registry.get(name, name)

    players: dict[str, str] = {}
    for team_players in info.get("players", {}).values():
        for name in team_players:
            players[pid(name)] = name

    rows: list[dict] = []
    balls_faced: dict[tuple[int, str], int] = {}

    for inn_idx, innings in enumerate(doc.get("innings", []), start=1):
        batting_team = innings.get("team")
        for over_obj in innings.get("overs", []):
            over = over_obj["over"]
            phase = derive_phase(fmt, over)
            for ball_idx, dl in enumerate(over_obj.get("deliveries", []), start=1):
                batter = pid(dl["batter"])
                extras = dl.get("extras", {})
                is_wide = "wides" in extras
                wickets = dl.get("wickets", [])
                wicket = wickets[0] if wickets else None
                dismissed = pid(wicket["player_out"]) if wicket else None
                striker_out = (
                    wicket is not None
                    and dismissed == batter
                    and wicket.get("kind") not in NON_BALL_DISMISSALS
                )
                runs = dl.get("runs", {})
                runs_batter = int(runs.get("batter", 0))

                key = (inn_idx, batter)
                faced = balls_faced.get(key, 0)
                if not is_wide:
                    balls_faced[key] = faced + 1

                rows.append(
                    {
                        "delivery_id": f"{match_id}:{inn_idx}:{over}.{ball_idx}",
                        "match_id": match_id,
                        "source_mask": 1,
                        "format": fmt,
                        "competition": competition,
                        "season": season,
                        "match_date": match_date,
                        "venue": venue,
                        "gender": gender,
                        "innings": inn_idx,
                        "over": over,
                        "ball_in_over": ball_idx,
                        "phase": phase,
                        "balls_faced_so_far": faced,
                        "batter_id": batter,
                        "bowler_id": pid(dl["bowler"]),
                        "nonstriker_id": pid(dl.get("non_striker")),
                        "batting_team": batting_team,
                        "runs_batter": runs_batter,
                        "runs_extras": int(runs.get("extras", 0)),
                        "runs_total": int(runs.get("total", 0)),
                        "extras_type": ",".join(sorted(extras)) if extras else None,
                        "is_wide": is_wide,
                        "is_wicket": wicket is not None,
                        "wicket_kind": wicket.get("kind") if wicket else None,
                        "dismissed_id": dismissed,
                        "outcome_class": outcome_class(runs_batter, is_wide, striker_out),
                    }
                )

    outcome = info.get("outcome", {})
    match_row = {
        "match_id": match_id,
        "format": fmt,
        "competition": competition,
        "season": season,
        "match_date": match_date,
        "venue": venue,
        "city": info.get("city"),
        "gender": gender,
        "teams": " v ".join(info.get("teams", [])),
        "winner": outcome.get("winner"),
    }
    return rows, match_row, players


def download(slug: str, dest: Path) -> Path:
    url = config.CRICSHEET_DOWNLOAD_URL.format(slug=slug)
    zip_path = dest / f"{slug}_json.zip"
    print(f"downloading {url} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    print(f"saved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return zip_path


def ingest_zip(zip_path: Path, competition_slug: str, flush_every: int = 500) -> dict:
    """Parse every match JSON in the zip; write deliveries/matches/players Parquet."""
    config.ensure_dirs()
    deliveries_out = config.DELIVERIES_DIR / f"{competition_slug}.parquet"
    matches_out = config.MATCHES_DIR / f"{competition_slug}.parquet"
    players_out = config.PLAYERS_DIR / f"{competition_slug}.parquet"

    writer = pq.ParquetWriter(deliveries_out, DELIVERY_SCHEMA)
    match_rows: list[dict] = []
    all_players: dict[str, str] = {}
    buffer: list[dict] = []
    n_matches = n_deliveries = 0

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".json")]
        for name in sorted(names):
            match_id = Path(name).stem
            try:
                rows, match_row, players = parse_match(match_id, zf.read(name))
            except Exception as e:  # malformed file: skip loudly, never abort the batch
                print(f"WARN: failed to parse {name}: {e}", file=sys.stderr)
                continue
            buffer.extend(rows)
            match_rows.append(match_row)
            all_players.update(players)
            n_matches += 1
            n_deliveries += len(rows)
            if n_matches % flush_every == 0:
                writer.write_table(pa.Table.from_pylist(buffer, schema=DELIVERY_SCHEMA))
                buffer.clear()
                print(f"  {n_matches} matches / {n_deliveries} deliveries ...")

    if buffer:
        writer.write_table(pa.Table.from_pylist(buffer, schema=DELIVERY_SCHEMA))
    writer.close()

    pq.write_table(pa.Table.from_pylist(match_rows, schema=MATCH_SCHEMA), matches_out)
    player_rows = [{"player_id": k, "name": v} for k, v in sorted(all_players.items())]
    pq.write_table(pa.Table.from_pylist(player_rows, schema=PLAYER_SCHEMA), players_out)

    stats = {"matches": n_matches, "deliveries": n_deliveries, "players": len(player_rows)}
    print(f"done: {stats} -> {deliveries_out}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--competition", default="ipl", help="cricsheet slug, e.g. ipl, t20s, odis")
    ap.add_argument("--skip-download", action="store_true", help="reuse existing zip")
    args = ap.parse_args()

    config.ensure_dirs()
    zip_path = config.CRICSHEET_RAW / f"{args.competition}_json.zip"
    if not args.skip_download or not zip_path.exists():
        zip_path = download(args.competition, config.CRICSHEET_RAW)
    ingest_zip(zip_path, args.competition)


if __name__ == "__main__":
    main()
