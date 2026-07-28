import { useState } from 'react'
import { api, type MatchupCell, type PlayerSearchRow } from '../api/client'
import PlayerSearch from '../components/PlayerSearch'
import { IconBall, IconBat, IconVersus } from '../components/Icons'

type H2H = MatchupCell & { runs: number; matches: number }

export default function MatchupExplorer() {
  const [batter, setBatter] = useState<PlayerSearchRow | null>(null)
  const [bowler, setBowler] = useState<PlayerSearchRow | null>(null)
  const [h2h, setH2h] = useState<H2H | null>(null)
  const [error, setError] = useState('')

  const load = (bat: PlayerSearchRow | null, bowl: PlayerSearchRow | null) => {
    setError('')
    setH2h(null)
    if (bat && bowl) {
      api
        .h2h(bat.player_id, bowl.player_id)
        .then(setH2h)
        .catch((e) => setError(String(e.message ?? e)))
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
          Matchup explorer
        </h1>
        <p className="mt-1.5 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
          Pick a batter and a bowler to see their head-to-head record and how predictable the contest is.
        </p>
      </header>

      <div className="grid items-center gap-4 md:grid-cols-[1fr_auto_1fr]">
        <div>
          <PlayerSearch role="batter" placeholder="Batter…" onPick={(r) => { setBatter(r); load(r, bowler) }} />
          {batter && (
            <p className="mt-2 flex items-center gap-1.5 text-sm font-medium" style={{ color: 'var(--brand)' }}>
              <IconBat className="text-[15px]" /> {batter.name}
            </p>
          )}
        </div>
        <div
          className="mx-auto hidden h-10 w-10 items-center justify-center rounded-full md:flex"
          style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}
          aria-hidden
        >
          <IconVersus className="text-[18px]" />
        </div>
        <div>
          <PlayerSearch role="bowler" placeholder="Bowler…" onPick={(r) => { setBowler(r); load(batter, r) }} />
          {bowler && (
            <p className="mt-2 flex items-center gap-1.5 text-sm font-medium" style={{ color: 'var(--brand)' }}>
              <IconBall className="text-[15px]" /> {bowler.name}
            </p>
          )}
        </div>
      </div>

      {error && (
        <div className="card px-4 py-3 text-sm" style={{ color: 'var(--text-secondary)' }}>
          {error}
        </div>
      )}

      {h2h && (
        <div className="card p-6">
          <h2 className="mb-5 text-lg font-semibold tracking-tight" style={{ color: 'var(--text-primary)' }}>
            {batter?.name} <span style={{ color: 'var(--text-muted)' }}>vs</span> {bowler?.name}
          </h2>
          <div className="grid grid-cols-2 gap-6 md:grid-cols-4">
            <Metric label="Balls" value={h2h.n} sub={`${h2h.matches} matches`} />
            <Metric label="Runs / SR" value={`${h2h.runs} @ ${h2h.strike_rate ?? '—'}`} />
            <Metric label="Dismissals" value={h2h.dismissals} />
            <Metric
              label="Entropy (norm)"
              value={h2h.value_norm.toFixed(3)}
              sub={h2h.reliable ? `95% CI [${(h2h.ci_lo / Math.log2(7)).toFixed(2)}, ${(h2h.ci_hi / Math.log2(7)).toFixed(2)}]` : `only ${h2h.n} balls — indicative`}
            />
          </div>
          <div className="mt-6">
            <h3 className="stat-label mb-2.5">Outcome counts</h3>
            <div className="flex flex-wrap gap-2.5">
              {Object.entries(h2h.counts).map(([cls, n]) => (
                <div key={cls} className="card-flat min-w-16 px-3.5 py-2 text-center">
                  <div className="text-xs" style={{ color: cls === 'W' ? 'var(--series-6)' : 'var(--text-muted)' }}>
                    {cls}
                  </div>
                  <div className="font-semibold tabular-nums" style={{ color: 'var(--text-primary)' }}>{n}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function Metric({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
  return (
    <div>
      <div className="stat-label">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums" style={{ color: 'var(--text-primary)' }}>
        {value}
      </div>
      {sub && <div className="mt-0.5 text-xs" style={{ color: 'var(--text-secondary)' }}>{sub}</div>}
    </div>
  )
}
