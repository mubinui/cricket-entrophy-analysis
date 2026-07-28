import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api, type Format, type PlayerSearchRow } from '../api/client'
import Segmented from '../components/Segmented'
import { UNPREDICTABILITY_EXPLAINER } from '../lib/labels'

export default function CountryPlayers() {
  const { country = 'Bangladesh' } = useParams<{ country: string }>()
  const [format, setFormat] = useState<Format>('T20')
  const [batters, setBatters] = useState<PlayerSearchRow[]>([])
  const [bowlers, setBowlers] = useState<PlayerSearchRow[]>([])
  const navigate = useNavigate()

  useEffect(() => {
    api.byCountry(country, 'batter', format).then(setBatters)
    api.byCountry(country, 'bowler', format).then(setBowlers)
  }, [country, format])

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
            {country} — all players in the data
          </h1>
          <p className="mt-1.5 max-w-3xl text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
            Everyone from {country} with at least 60 balls in {format} cricket (internationals and
            leagues combined). Click a player to open their full profile.{' '}
            {UNPREDICTABILITY_EXPLAINER}
          </p>
        </div>
        <Segmented options={['T20', 'ODI'] as const} value={format} onChange={setFormat} />
      </header>

      <div className="card p-5">
        <div className="mb-3 flex items-center gap-2">
          <h2 className="font-semibold" style={{ color: 'var(--text-primary)' }}>
            Batters
          </h2>
          <span className="badge badge-brand tabular-nums">{batters.length}</span>
        </div>
        <div className="scroll-slim max-h-[28rem] overflow-y-auto">
          <table className="tbl tbl-click">
            <thead className="sticky top-0 z-10" style={{ background: 'var(--surface-1)' }}>
              <tr>
                <th>Player</th>
                <th className="num">Balls faced</th>
                <th className="num">Runs</th>
                <th className="num">Strike rate</th>
                <th className="num">Average</th>
                <th className="num !pr-0">Unpredictability (0–1)</th>
              </tr>
            </thead>
            <tbody>
              {batters.map((r) => (
                <tr key={r.player_id} onClick={() => navigate(`/batter/${r.player_id}`)}>
                  <td style={{ color: 'var(--text-primary)' }}>
                    <span className="font-medium">{r.full_name ?? r.name}</span>
                    <span className="ml-2 text-xs" style={{ color: 'var(--text-muted)' }}>{r.name}</span>
                  </td>
                  <td className="num">{r.balls.toLocaleString()}</td>
                  <td className="num">{r.runs?.toLocaleString() ?? '—'}</td>
                  <td className="num">{r.strike_rate}</td>
                  <td className="num">{r.average ?? '—'}</td>
                  <td className="num !pr-0">{r.entropy_norm?.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card p-5">
        <div className="mb-1 flex items-center gap-2">
          <h2 className="font-semibold" style={{ color: 'var(--text-primary)' }}>
            Bowlers
          </h2>
          <span className="badge badge-brand tabular-nums">{bowlers.length}</span>
        </div>
        <p className="mb-3 text-xs" style={{ color: 'var(--text-muted)' }}>
          “Variety conceded” = how mixed the results of their bowling are; lower usually means more control.
        </p>
        <div className="scroll-slim max-h-[28rem] overflow-y-auto">
          <table className="tbl tbl-click">
            <thead className="sticky top-0 z-10" style={{ background: 'var(--surface-1)' }}>
              <tr>
                <th>Player</th>
                <th>Bowling style</th>
                <th className="num">Balls bowled</th>
                <th className="num">Wickets</th>
                <th className="num">Economy (runs/over)</th>
                <th className="num !pr-0">Variety conceded (0–1)</th>
              </tr>
            </thead>
            <tbody>
              {bowlers.map((r) => (
                <tr key={r.player_id} onClick={() => navigate(`/bowler/${r.player_id}`)}>
                  <td style={{ color: 'var(--text-primary)' }}>
                    <span className="font-medium">{r.full_name ?? r.name}</span>
                    <span className="ml-2 text-xs" style={{ color: 'var(--text-muted)' }}>{r.name}</span>
                  </td>
                  <td>{r.bowling_style ?? '—'}</td>
                  <td className="num">{r.balls.toLocaleString()}</td>
                  <td className="num">{r.wickets}</td>
                  <td className="num">{r.economy ?? '—'}</td>
                  <td className="num !pr-0">{r.conceded_entropy_norm?.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
