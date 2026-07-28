// Strengths & weaknesses, generated from the player's own data with
// sample-size guards. Every sentence shows its evidence.

import { useEffect, useState } from 'react'
import { IconArrowDown, IconArrowUp } from './Icons'

interface Finding {
  sentence: string
  context: string
  ctx: string
  balls: number
  strike_rate: number
  dismissal_rate: number
}
interface Report {
  format: string | null
  strengths: Finding[]
  weaknesses: Finding[]
  includes_video_evidence: boolean
}

export default function ReportCard({ playerId, role }: { playerId: string; role: 'batter' | 'bowler' }) {
  const [report, setReport] = useState<Report | null>(null)

  useEffect(() => {
    fetch(`/api/players/${playerId}/report?role=${role}`)
      .then((r) => r.json())
      .then(setReport)
      .catch(() => setReport(null))
  }, [playerId, role])

  if (!report?.format || (!report.strengths.length && !report.weaknesses.length)) return null

  return (
    <div className="card p-5">
      <div className="flex items-center gap-2">
        <h2 className="font-semibold" style={{ color: 'var(--text-primary)' }}>
          Strengths &amp; weaknesses
        </h2>
        <span className="badge badge-neutral">{report.format}</span>
      </div>
      <p className="mb-4 mt-1 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
        Each pattern is compared with what is typical for that exact situation across the whole league —
        so "at the death" is judged against death-overs norms, not the player's own average. Only patterns
        backed by 30+ balls are shown.
        {report.includes_video_evidence
          ? ' Includes evidence from analyzed video (ball length/line, footwork).'
          : ' Process match videos to add ball-length, line, and footwork evidence.'}
      </p>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl p-4" style={{ background: 'var(--good-soft)' }}>
          <h3 className="mb-2.5 flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--series-2)' }}>
            <IconArrowUp className="text-[14px]" /> Strengths
          </h3>
          <ul className="space-y-2">
            {report.strengths.map((f, i) => (
              <li key={i} className="flex gap-2 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                <span aria-hidden className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: 'var(--series-2)' }} />
                <span>{f.sentence}</span>
              </li>
            ))}
            {!report.strengths.length && (
              <li className="text-sm" style={{ color: 'var(--text-muted)' }}>
                No situation where they clearly beat the league norm.
              </li>
            )}
          </ul>
        </div>
        <div className="rounded-xl p-4" style={{ background: 'var(--bad-soft)' }}>
          <h3 className="mb-2.5 flex items-center gap-1.5 text-sm font-semibold" style={{ color: 'var(--series-6)' }}>
            <IconArrowDown className="text-[14px]" /> Weaknesses
          </h3>
          <ul className="space-y-2">
            {report.weaknesses.map((f, i) => (
              <li key={i} className="flex gap-2 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                <span aria-hidden className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: 'var(--series-6)' }} />
                <span>{f.sentence}</span>
              </li>
            ))}
            {!report.weaknesses.length && (
              <li className="text-sm" style={{ color: 'var(--text-muted)' }}>
                No situation where they clearly fall below the league norm.
              </li>
            )}
          </ul>
        </div>
      </div>
    </div>
  )
}
