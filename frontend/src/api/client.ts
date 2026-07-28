// Typed client for the analytics API (proxied to :8000 in dev).

export interface MetricCell {
  value: number
  value_norm: number
  n: number
  k: number
  ci_lo: number
  ci_hi: number
  estimator: string
  reliable: boolean
  counts: Record<string, number>
}

export interface EntropyProfile {
  player_id: string
  role: string
  by: string
  marginal: MetricCell
  cells: Record<string, MetricCell>
  conditional_entropy: number
  mutual_information: number
  mutual_information_norm: number
}

export interface PlayerSearchRow {
  player_id: string
  name: string
  full_name?: string | null
  country?: string | null
  balls: number
  runs?: number
  strike_rate?: number
  average?: number | null
  economy?: number | null
  wickets?: number
  entropy_norm?: number
  conceded_entropy_norm?: number
  mi_vs_kind?: number
  batting_hand?: string | null
  bowling_style?: string | null
  bowler_kind?: string | null
}

export interface Profile {
  player_id: string
  name: string
  full_name?: string | null
  country?: string | null
  batting_hand?: string | null
  bowling_style?: string | null
  bowler_kind?: string | null
  playing_role?: string | null
  batting: {
    balls: number
    runs: number
    dismissals: number
    matches: number
    strike_rate: number
    average: number | null
    first_match: string
    last_match: string
  } | null
  bowling: {
    balls: number
    deliveries: number
    runs_conceded: number
    wickets: number
    matches: number
    economy: number | null
    bowling_strike_rate: number | null
  } | null
}

export interface TimelinePoint {
  match_id: string
  date: string
  n: number
  value: number
  value_norm: number
  strike_rate: number
}

export interface MatchupCell extends MetricCell {
  context: string
  strike_rate: number | null
  dismissals: number
  average: number | null
}

export interface MatchupMatrix {
  batter_id: string
  outcome_classes: string[]
  cells: MatchupCell[]
  mutual_information: number
  mutual_information_norm: number
}

export interface Summary {
  matches: number
  deliveries: number
  players: number
  first_match: string
  last_match: string
  competitions: { competition: string; matches: number }[]
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new Error(`${res.status}: ${(await res.json()).detail ?? res.statusText}`)
  return res.json()
}

export type Format = 'T20' | 'ODI' | 'Test'

export const api = {
  summary: () => get<Summary>('/api/meta/summary'),
  search: (q: string, role: 'batter' | 'bowler', format: Format = 'T20', minBalls = 60) =>
    get<PlayerSearchRow[]>(
      `/api/players?q=${encodeURIComponent(q)}&role=${role}&format=${format}&min_balls=${minBalls}`,
    ),
  byCountry: (country: string, role: 'batter' | 'bowler', format: Format = 'T20') =>
    get<PlayerSearchRow[]>(
      `/api/players?country=${encodeURIComponent(country)}&role=${role}&format=${format}&min_balls=60&limit=300`,
    ),
  quadrant: (role: 'batter' | 'bowler', format: Format = 'T20', minBalls = 500) =>
    get<PlayerSearchRow[]>(
      `/api/players/quadrant?role=${role}&format=${format}&min_balls=${minBalls}`,
    ),
  profile: (id: string) => get<Profile>(`/api/players/${id}/profile`),
  entropy: (id: string, role: 'batter' | 'bowler', by: string) =>
    get<EntropyProfile>(`/api/players/${id}/entropy?role=${role}&by=${by}`),
  timeline: (id: string, role: 'batter' | 'bowler', window = 120) =>
    get<TimelinePoint[]>(`/api/players/${id}/timeline?role=${role}&window=${window}`),
  matrix: (batterId: string) => get<MatchupMatrix>(`/api/matchups/matrix?batter_id=${batterId}`),
  h2h: (batterId: string, bowlerId: string) =>
    get<MatchupCell & { runs: number; matches: number }>(
      `/api/matchups/h2h?batter_id=${batterId}&bowler_id=${bowlerId}`,
    ),
}
