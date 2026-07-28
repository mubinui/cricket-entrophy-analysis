import { useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import {
  api,
  type EntropyProfile,
  type MatchupMatrix,
  type Profile,
  type TimelinePoint,
} from '../api/client'
import StatTile from '../components/StatTile'
import ReportCard from '../components/ReportCard'
import ProfileSkeleton from '../components/Skeleton'
import { IconBat } from '../components/Icons'
import EntropyCells from '../components/charts/EntropyCells'
import OutcomeStacked from '../components/charts/OutcomeStacked'
import Timeline from '../components/charts/Timeline'

export default function BatterProfile() {
  const { id } = useParams<{ id: string }>()
  const [profile, setProfile] = useState<Profile | null>(null)
  const [byKind, setByKind] = useState<EntropyProfile | null>(null)
  const [byPhase, setByPhase] = useState<EntropyProfile | null>(null)
  const [byFormat, setByFormat] = useState<EntropyProfile | null>(null)
  const [timeline, setTimeline] = useState<TimelinePoint[]>([])
  const [matrix, setMatrix] = useState<MatchupMatrix | null>(null)

  useEffect(() => {
    if (!id) return
    api.profile(id).then(setProfile)
    api.entropy(id, 'batter', 'bowler_kind').then(setByKind)
    api.entropy(id, 'batter', 'phase').then(setByPhase)
    api.entropy(id, 'batter', 'format').then(setByFormat)
    api.timeline(id, 'batter').then(setTimeline)
    api.matrix(id).then(setMatrix).catch(() => setMatrix(null))
  }, [id])

  if (!profile) return <ProfileSkeleton />
  const b = profile.batting

  return (
    <div className="space-y-6">
      <header className="flex items-center gap-4">
        <div
          className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl text-[26px]"
          style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}
        >
          <IconBat />
        </div>
        <div>
          <h1 className="text-2xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
            {profile.full_name ?? profile.name}
          </h1>
          <p className="mt-0.5 text-sm" style={{ color: 'var(--text-secondary)' }}>
            {[
              profile.country,
              profile.batting_hand === 'R' ? 'right-hand bat' : profile.batting_hand === 'L' ? 'left-hand bat' : null,
              profile.playing_role,
            ]
              .filter(Boolean)
              .join(' · ')}
          </p>
        </div>
      </header>

      {b && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          <StatTile label="Balls faced" value={b.balls.toLocaleString()} sub={`${b.matches} matches`} />
          <StatTile label="Runs" value={b.runs.toLocaleString()} />
          <StatTile label="Strike rate" value={b.strike_rate} />
          <StatTile label="Average" value={b.average ?? '—'} />
          <StatTile
            label="Unpredictability"
            value={byKind ? byKind.marginal.value_norm.toFixed(2) : '—'}
            sub="0 = same result every ball · 1 = impossible to guess"
            accent
          />
        </div>
      )}

      {id && <ReportCard playerId={id} role="batter" />}

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card p-5">
          {byKind && <EntropyCells cells={byKind.cells} title="How unpredictable is this batter vs fast bowling and spin?" />}
          {byKind && (
            <p className="mt-2 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              Matchup effect:{' '}
              <b style={{ color: 'var(--text-primary)' }}>
                {byKind.mutual_information < 0.01 ? 'small' : byKind.mutual_information < 0.03 ? 'moderate' : 'large'}
              </b>{' '}
              ({byKind.mutual_information.toFixed(3)} bits) — how much this batter's results change depending on
              the type of bowling. The bigger it is, the more a captain can exploit the matchup.
            </p>
          )}
        </div>
        <div className="card p-5">
          {byPhase && <EntropyCells cells={byPhase.cells} title="How unpredictable in each part of the innings?" />}
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card p-5">
          {byKind && <OutcomeStacked cells={byKind.cells} title="What each ball becomes, vs fast bowling and spin" />}
        </div>
        <div className="card p-5">
          {byPhase && <OutcomeStacked cells={byPhase.cells} title="What each ball becomes, by part of the innings" />}
        </div>
      </div>

      {byFormat && Object.keys(byFormat.cells).length > 1 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="card p-5">
            <EntropyCells cells={byFormat.cells} title="By format — T20 and one-day cricket play differently" />
          </div>
          <div className="card p-5">
            <OutcomeStacked cells={byFormat.cells} title="What each ball becomes, by format" />
          </div>
        </div>
      )}

      {timeline.length > 2 && (
        <div className="card p-5">
          <Timeline points={timeline} title="Form over a career — unpredictability across the most recent 120 balls, updated every innings" />
        </div>
      )}

      {matrix && (
        <div className="card p-5">
          <h2 className="mb-1 font-semibold" style={{ color: 'var(--text-primary)' }}>
            Matchups — how this batter does against each bowling style
          </h2>
          <p className="mb-3 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
            Look for rows where strike rate drops and dismissals rise: that style troubles this batter.
            Greyed rows have fewer than 30 balls — not enough to judge.
          </p>
          <div className="scroll-slim overflow-x-auto">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Bowling style</th>
                  <th className="num">Balls faced</th>
                  <th className="num">Strike rate</th>
                  <th className="num">Average</th>
                  <th className="num">Times out</th>
                  <th className="num">Unpredictability (0–1)</th>
                  <th className="num !pr-0">Likely range</th>
                </tr>
              </thead>
              <tbody>
                {matrix.cells.map((c) => (
                  <tr key={c.context} style={{ opacity: c.reliable ? 1 : 0.45 }}>
                    <td style={{ color: 'var(--text-primary)' }}>{c.context}</td>
                    <td className="num">{c.n}</td>
                    <td className="num">{c.strike_rate ?? '—'}</td>
                    <td className="num">{c.average ?? '—'}</td>
                    <td className="num">{c.dismissals}</td>
                    <td className="num">{c.value_norm.toFixed(3)}</td>
                    <td className="num !pr-0">
                      [{(c.ci_lo / Math.log2(7)).toFixed(2)}, {(c.ci_hi / Math.log2(7)).toFixed(2)}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
