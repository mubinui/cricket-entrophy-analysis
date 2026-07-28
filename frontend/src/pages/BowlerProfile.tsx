import { useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import { api, type EntropyProfile, type Profile, type TimelinePoint } from '../api/client'
import StatTile from '../components/StatTile'
import ReportCard from '../components/ReportCard'
import ProfileSkeleton from '../components/Skeleton'
import { IconBall } from '../components/Icons'
import EntropyCells from '../components/charts/EntropyCells'
import OutcomeStacked from '../components/charts/OutcomeStacked'
import Timeline from '../components/charts/Timeline'

export default function BowlerProfile() {
  const { id } = useParams<{ id: string }>()
  const [profile, setProfile] = useState<Profile | null>(null)
  const [byPhase, setByPhase] = useState<EntropyProfile | null>(null)
  const [byHand, setByHand] = useState<EntropyProfile | null>(null)
  const [timeline, setTimeline] = useState<TimelinePoint[]>([])

  useEffect(() => {
    if (!id) return
    api.profile(id).then(setProfile)
    api.entropy(id, 'bowler', 'phase').then(setByPhase)
    api.entropy(id, 'bowler', 'batter_hand').then(setByHand)
    api.timeline(id, 'bowler').then(setTimeline)
  }, [id])

  if (!profile) return <ProfileSkeleton />
  const w = profile.bowling

  return (
    <div className="space-y-6">
      <header className="flex items-center gap-4">
        <div
          className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl text-[26px]"
          style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}
        >
          <IconBall />
        </div>
        <div>
          <h1 className="text-2xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
            {profile.full_name ?? profile.name}
          </h1>
          <p className="mt-0.5 text-sm" style={{ color: 'var(--text-secondary)' }}>
            {[profile.country, profile.bowling_style, profile.bowler_kind].filter(Boolean).join(' · ')}
          </p>
        </div>
      </header>

      {w && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          <StatTile label="Balls bowled" value={w.balls.toLocaleString()} sub={`${w.matches} matches`} />
          <StatTile label="Wickets" value={w.wickets} />
          <StatTile label="Economy" value={w.economy ?? '—'} />
          <StatTile label="Strike rate" value={w.bowling_strike_rate ?? '—'} sub="balls per wicket — lower is better" />
          <StatTile
            label="Variety conceded"
            value={byPhase ? byPhase.marginal.value_norm.toFixed(2) : '—'}
            sub="how mixed the results of their bowling are (0–1); lower usually means more control"
            accent
          />
        </div>
      )}

      <p className="max-w-3xl text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
        These numbers describe <b>what happens off this bowler's deliveries</b> (dots, runs, wickets) —
        scorecards don't record what kind of ball was bowled. Whether the bowler <i>varies their deliveries</i>
        (length, line, pace changes) comes from the video analysis as more footage is processed.
      </p>

      {id && <ReportCard playerId={id} role="bowler" />}

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card p-5">
          {byPhase && <EntropyCells cells={byPhase.cells} title="Variety of results conceded, in each part of the innings" />}
        </div>
        <div className="card p-5">
          {byHand && <EntropyCells cells={byHand.cells} title="Against right-handed (R) and left-handed (L) batters" />}
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card p-5">
          {byPhase && <OutcomeStacked cells={byPhase.cells} title="What each ball they bowl becomes, by part of the innings" />}
        </div>
        <div className="card p-5">
          {byHand && <OutcomeStacked cells={byHand.cells} title="What each ball becomes, vs right- and left-handers" />}
        </div>
      </div>

      {timeline.length > 2 && (
        <div className="card p-5">
          <Timeline points={timeline} title="Form over a career — variety conceded across the most recent 120 balls bowled" />
        </div>
      )}
    </div>
  )
}
