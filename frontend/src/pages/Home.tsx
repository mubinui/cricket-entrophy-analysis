import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type Format, type PlayerSearchRow, type Summary } from '../api/client'
import PlayerSearch from '../components/PlayerSearch'
import StatTile from '../components/StatTile'
import Segmented from '../components/Segmented'
import Quadrant from '../components/charts/Quadrant'
import { IconAlert } from '../components/Icons'

export default function Home() {
  const [summary, setSummary] = useState<Summary | null>(null)
  const [quadrant, setQuadrant] = useState<PlayerSearchRow[]>([])
  const [role, setRole] = useState<'batter' | 'bowler'>('batter')
  const [format, setFormat] = useState<Format>('T20')
  const [error, setError] = useState('')
  const navigate = useNavigate()

  useEffect(() => {
    api.summary().then(setSummary).catch((e) => setError(String(e)))
  }, [])
  useEffect(() => {
    api.quadrant(role, format, 1000).then(setQuadrant).catch((e) => setError(String(e)))
  }, [role, format])

  return (
    <div className="space-y-6">
      <header className="max-w-3xl">
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl" style={{ color: 'var(--text-primary)' }}>
          Find the players opponents can't plan for
        </h1>
        <p className="mt-2 text-sm leading-relaxed sm:text-base" style={{ color: 'var(--text-secondary)' }}>
          Ball-by-ball records turned into selection intelligence — how unpredictable each player is,
          where it pays off, and which matchups to exploit.
        </p>
      </header>

      {error && (
        <div
          className="card flex items-center gap-3 px-4 py-3 text-sm"
          style={{ color: 'var(--series-6)', borderColor: 'var(--series-6)' }}
        >
          <IconAlert className="shrink-0 text-[18px]" />
          <span>{error} — is the API running? (make api)</span>
        </div>
      )}

      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <StatTile
          label="Matches"
          value={summary ? summary.matches.toLocaleString() : '—'}
          sub={summary?.competitions[0]?.competition}
        />
        <StatTile label="Deliveries" value={summary ? summary.deliveries.toLocaleString() : '—'} />
        <StatTile label="Players" value={summary ? summary.players.toLocaleString() : '—'} />
        <StatTile
          label="Coverage"
          value={summary ? `${summary.first_match.slice(0, 4)}–${summary.last_match.slice(0, 4)}` : '—'}
        />
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <PlayerSearch role="batter" placeholder="Find a batter…" onPick={(r) => navigate(`/batter/${r.player_id}`)} />
        <PlayerSearch role="bowler" placeholder="Find a bowler…" onPick={(r) => navigate(`/bowler/${r.player_id}`)} />
      </div>

      <div className="card p-5 sm:p-6">
        <div className="mb-3 flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <h2 className="font-semibold" style={{ color: 'var(--text-primary)' }}>
              Who is hard to predict — and does it pay off?
            </h2>
            <p className="mt-1 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              Every dot is a player (at least 1,000 balls).{' '}
              {role === 'batter'
                ? 'Further right = harder to guess what they will do with each ball; higher up = they score faster. Top-right is the nightmare corner for bowling plans.'
                : 'Further right = the results of their bowling vary more; lower down = they give away fewer runs per over. Bottom-left bowlers control the game.'}{' '}
              Hover for details, click to open the profile.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Segmented options={['T20', 'ODI'] as const} value={format} onChange={setFormat} />
            <Segmented
              options={['batter', 'bowler'] as const}
              value={role}
              onChange={setRole}
              labels={{ batter: 'Batters', bowler: 'Bowlers' }}
            />
          </div>
        </div>
        <Quadrant rows={quadrant} role={role} />
      </div>
    </div>
  )
}
