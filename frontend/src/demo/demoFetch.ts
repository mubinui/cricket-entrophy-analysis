// Demo mode: serve the dashboard from static JSON fixtures instead of a live API.
//
// GitHub Pages is static hosting, so there is no backend to talk to. When
// VITE_DEMO=1, this patches window.fetch so every /api/... request is answered
// from a file under public/demo-api/ that was snapshotted from a real running
// API by scripts/build_demo_fixtures.py.
//
// Patching fetch globally (rather than routing calls through api/client.ts)
// covers the call sites that use raw fetch — ReportCard and VideoIngest — so
// none of the page code needs a demo-specific branch.

/**
 * Map a request path to its fixture filename.
 *
 * MUST stay in lockstep with `slug()` in scripts/build_demo_fixtures.py — the
 * generator writes these names and this reads them back.
 */
export function slug(pathWithQuery: string): string {
  return pathWithQuery.replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '')
}

/** Fixtures are absent for unvisited players; fall back to a shape the UI tolerates. */
function emptyFallback(path: string): unknown {
  if (path.startsWith('/api/players/') && path.includes('/report')) {
    return { player_id: '', role: 'batter', format: null, strengths: [], weaknesses: [] }
  }
  // List endpoints (search, quadrant, videos, timeline) all render fine on [].
  return []
}

export function installDemoFetch(): void {
  const realFetch = window.fetch.bind(window)
  const base = import.meta.env.BASE_URL // '/cricket-entrophy-analysis/' on Pages

  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url

    if (!url.startsWith('/api/')) return realFetch(input as RequestInfo, init)

    // Uploads have no meaning without a backend; fail loudly rather than hang.
    if ((init?.method ?? 'GET').toUpperCase() !== 'GET') {
      return new Response(
        JSON.stringify({ detail: 'Read-only demo — video processing needs the real backend.' }),
        { status: 501, headers: { 'Content-Type': 'application/json' } },
      )
    }

    const res = await realFetch(`${base}demo-api/${slug(url)}.json`)
    if (res.ok) return res

    return new Response(JSON.stringify(emptyFallback(url)), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  }
}
