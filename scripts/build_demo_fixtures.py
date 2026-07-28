"""Snapshot a running API into static JSON fixtures for the GitHub Pages demo.

GitHub Pages serves static files only, so the demo build answers every /api/...
request from a file written here (see frontend/src/demo/demoFetch.ts).

Run against a live API — the Docker stack or `make api`:

    python scripts/build_demo_fixtures.py --api http://localhost:8000

Only the paths the demo actually needs are captured; the fetch shim degrades
gracefully to an empty payload for anything missing, so an unvisited player
renders as empty rather than crashing the page.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "frontend" / "public" / "demo-api"

# Players featured in the demo. Kept small: every extra player multiplies the
# profile/entropy/timeline/matrix/report fan-out below.
FEATURED_BATTERS = [
    "7dc35884",  # Shakib Al Hasan
    "0404d43c",  # Liton Das
    "3b041a12",  # Tamim Iqbal
    "ba607b88",  # V Kohli
]
FEATURED_BOWLERS = [
    "0a8fce53",  # Mustafizur Rahman
    "462411b3",  # JJ Bumrah
    "5f547c8b",  # Rashid Khan
]

FORMATS = ["T20", "ODI"]
ROLES = ["batter", "bowler"]
COUNTRIES = ["Bangladesh"]


def slug(path_with_query: str) -> str:
    """Fixture filename for a request path.

    MUST stay in lockstep with `slug()` in frontend/src/demo/demoFetch.ts.
    """
    return re.sub(r"[^a-zA-Z0-9]+", "_", path_with_query).strip("_")


def demo_paths(api: str) -> list[str]:
    """Every API path the demo pages request, mirroring the client exactly."""
    paths = ["/api/meta/summary", "/api/videos"]

    # Home: quadrant toggles (role x format), min_balls=1000 as Home.tsx passes.
    for role in ROLES:
        for fmt in FORMATS:
            paths.append(f"/api/players/quadrant?role={role}&format={fmt}&min_balls=1000")

    # Country page: byCountry(country, role, format).
    for country in COUNTRIES:
        for role in ROLES:
            for fmt in FORMATS:
                paths.append(
                    f"/api/players?country={country}&role={role}"
                    f"&format={fmt}&min_balls=60&limit=300"
                )

    # Profiles. `by` values mirror BatterProfile.tsx / BowlerProfile.tsx.
    for pid in FEATURED_BATTERS:
        paths += [
            f"/api/players/{pid}/profile",
            f"/api/players/{pid}/entropy?role=batter&by=bowler_kind",
            f"/api/players/{pid}/entropy?role=batter&by=phase",
            f"/api/players/{pid}/entropy?role=batter&by=format",
            f"/api/players/{pid}/timeline?role=batter&window=120",
            f"/api/matchups/matrix?batter_id={pid}",
            f"/api/players/{pid}/report?role=batter",
        ]
    for pid in FEATURED_BOWLERS:
        paths += [
            f"/api/players/{pid}/profile",
            f"/api/players/{pid}/entropy?role=bowler&by=phase",
            f"/api/players/{pid}/entropy?role=bowler&by=batter_hand",
            f"/api/players/{pid}/timeline?role=bowler&window=120",
            f"/api/players/{pid}/report?role=bowler",
        ]

    # Video page: the deliveries table for each processed video.
    try:
        with urllib.request.urlopen(f"{api}/api/videos", timeout=30) as r:
            for v in json.load(r):
                paths.append(f"/api/videos/{v['video_id']}/deliveries")
    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
        print(f"  ! could not enumerate videos ({exc}); skipping deliveries", file=sys.stderr)

    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000", help="base URL of a running API")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    paths = demo_paths(args.api.rstrip("/"))
    written = failed = 0

    for path in paths:
        url = f"{args.api.rstrip('/')}{path}"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                payload = json.load(r)
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            print(f"  ! {path} -> {exc}", file=sys.stderr)
            failed += 1
            continue

        dest = args.out / f"{slug(path)}.json"
        # separators: these ship to a browser, so drop the incidental whitespace.
        dest.write_text(json.dumps(payload, separators=(",", ":")))
        written += 1
        print(f"  + {dest.name}")

    total = sum(f.stat().st_size for f in args.out.glob("*.json"))
    print(f"\n{written} fixtures written to {args.out} ({total / 1024:.0f} KB), {failed} failed")
    return 1 if failed and not written else 0


if __name__ == "__main__":
    raise SystemExit(main())
