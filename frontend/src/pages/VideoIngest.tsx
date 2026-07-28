import { useCallback, useEffect, useRef, useState } from 'react'
import {
  IconAlert,
  IconCheck,
  IconCheckCircle,
  IconEye,
  IconPlay,
  IconSpinner,
  IconUpload,
} from '../components/Icons'

interface StageInfo {
  state: 'pending' | 'running' | 'done' | 'error'
  pct: number
  message: string
}
interface VideoStatus {
  video_id: string
  filename: string
  match_id: string | null
  match_id_guessed?: boolean
  created: string
  state: string
  stages: Record<string, StageInfo>
}
interface VideoDelivery {
  t_score_change: number
  over: number
  ball_legal: number
  innings?: number
  ocr_runs_delta: number
  batter: string | null
  bowler: string | null
  outcome_class: string | null
  runs_total: number | null
  align_conf: number
  clip: string | null
  length_bin?: string | null
  line_bin?: string | null
  footwork?: string | null
  swing?: string | null
  shot_type?: string | null
  debug?: string | null
  pose_sentence?: string | null
}
interface MatchRow {
  match_id: string
  match_date: string
  teams: string
  venue: string
  season: string
}

const STAGE_LABELS: Record<string, string> = {
  normalize: '1 · Normalize video',
  ocr: '2 · Read scoreboard (OCR)',
  align: '3 · Match to ball-by-ball data',
  clips: '4 · Cut per-delivery clips',
}

function StageIcon({ state }: { state: StageInfo['state'] }) {
  if (state === 'done') return <IconCheckCircle className="text-[16px]" style={{ color: 'var(--brand)' }} />
  if (state === 'running') return <IconSpinner className="text-[16px]" style={{ color: 'var(--brand)' }} />
  if (state === 'error') return <IconAlert className="text-[16px]" style={{ color: 'var(--series-6)' }} />
  return (
    <span
      className="mx-[5px] inline-block h-1.5 w-1.5 rounded-full"
      style={{ background: 'var(--baseline)' }}
    />
  )
}

export default function VideoIngest() {
  const [videos, setVideos] = useState<VideoStatus[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [deliveries, setDeliveries] = useState<VideoDelivery[]>([])
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [matchQ, setMatchQ] = useState('')
  const [matches, setMatches] = useState<MatchRow[]>([])
  const [matchId, setMatchId] = useState<string | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)
  const [viewing, setViewing] = useState<VideoDelivery | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    const vs: VideoStatus[] = await (await fetch('/api/videos')).json()
    setVideos(vs)
    if (!selected && vs.length) {
      setSelected(vs[0].video_id)
      return
    }
    if (selected) {
      const ds = await (await fetch(`/api/videos/${selected}/deliveries`)).json()
      setDeliveries(ds)
    }
  }, [selected])

  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 2500)
    return () => clearInterval(t)
  }, [refresh])

  useEffect(() => {
    if (matchQ.length < 2) return
    const t = setTimeout(async () => {
      setMatches(await (await fetch(`/api/videos/matches/search?q=${encodeURIComponent(matchQ)}`)).json())
    }, 250)
    return () => clearTimeout(t)
  }, [matchQ])

  const upload = async (file: File) => {
    setUploading(true)
    const form = new FormData()
    form.append('file', file)
    if (matchId) form.append('match_id', matchId)
    const res = await fetch('/api/videos', { method: 'POST', body: form })
    const status: VideoStatus = await res.json()
    setUploading(false)
    setSelected(status.video_id)
    refresh()
  }

  const current = videos.find((v) => v.video_id === selected)

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
          Video analysis
        </h1>
        <p className="mt-1.5 max-w-3xl text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
          Drop a recorded broadcast video. The pipeline reads the scoreboard overlay to find every
          delivery, matches each one to the ball-by-ball record (batter, bowler, outcome — self-checked
          against the score), and cuts a reviewable clip per ball. Picking the match below is optional —
          the scoreboard usually identifies it automatically.
        </p>
      </header>

      <div className="grid gap-4 md:grid-cols-2">
        <div
          className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 text-center transition-colors duration-150"
          style={{
            borderColor: dragging ? 'var(--brand)' : 'var(--baseline)',
            background: dragging ? 'var(--brand-soft)' : 'var(--brand-softer)',
          }}
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            const f = e.dataTransfer.files?.[0]
            if (f) upload(f)
          }}
        >
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
          />
          <div
            className="flex h-12 w-12 items-center justify-center rounded-full text-[22px]"
            style={{ background: 'var(--brand-soft)', color: 'var(--brand)' }}
          >
            {uploading ? <IconSpinner /> : <IconUpload />}
          </div>
          <div className="mt-3 font-medium" style={{ color: 'var(--text-primary)' }}>
            {uploading ? 'Uploading…' : 'Drop match video here or click to choose'}
          </div>
          <div className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
            .mp4 / .mov / .mkv — processed locally, nothing leaves this machine
          </div>
        </div>

        <div className="card p-5">
          <div className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
            Which match is this? <span style={{ color: 'var(--text-muted)' }}>(optional)</span>
          </div>
          <input
            value={matchQ}
            onChange={(e) => setMatchQ(e.target.value)}
            placeholder="Search teams / venue / season…"
            className="input mt-2 w-full px-3.5 py-2 text-sm"
          />
          {matchId && (
            <div className="mt-2.5 flex items-center gap-1.5 text-sm font-medium" style={{ color: 'var(--brand)' }}>
              <IconCheck className="text-[14px]" />
              {matches.find((m) => m.match_id === matchId)?.teams ?? matchId}
            </div>
          )}
          <ul className="scroll-slim mt-2 max-h-40 space-y-0.5 overflow-y-auto text-sm">
            {matches.map((m) => (
              <li key={m.match_id}>
                <button
                  className="w-full rounded-lg px-2.5 py-1.5 text-left transition-colors duration-100 hover:bg-(--brand-softer)"
                  style={{ color: 'var(--text-secondary)' }}
                  onClick={() => setMatchId(m.match_id)}
                >
                  {m.match_date} — {m.teams} <span style={{ color: 'var(--text-muted)' }}>({m.venue})</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {videos.length > 0 && (
        <div className="card p-5">
          <h2 className="mb-3 font-semibold" style={{ color: 'var(--text-primary)' }}>
            Processed videos
          </h2>
          <div className="flex flex-wrap gap-2">
            {videos.map((v) => (
              <button
                key={v.video_id}
                onClick={() => setSelected(v.video_id)}
                className="card-flat card-hover px-3.5 py-2 text-left text-sm"
                style={
                  selected === v.video_id
                    ? { borderColor: 'var(--brand-border)', background: 'var(--brand-softer)' }
                    : undefined
                }
              >
                <div className="font-medium" style={{ color: 'var(--text-primary)' }}>{v.filename}</div>
                <div className="mt-0.5 flex items-center gap-1.5 text-xs" style={{ color: 'var(--text-muted)' }}>
                  {v.created}
                  <span className={`badge ${v.state === 'error' ? '' : 'badge-neutral'}`}
                    style={v.state === 'error' ? { background: 'var(--bad-soft)', color: 'var(--series-6)' } : undefined}
                  >
                    {v.state}
                  </span>
                </div>
              </button>
            ))}
          </div>

          {current && (
            <div className="mt-5 space-y-2.5">
              {Object.entries(current.stages).map(([name, s]) => (
                <div key={name} className="flex items-center gap-3 text-sm">
                  <StageIcon state={s.state} />
                  <div className="w-52 shrink-0" style={{ color: 'var(--text-secondary)' }}>
                    {STAGE_LABELS[name] ?? name}
                  </div>
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full" style={{ background: 'var(--grid)' }}>
                    <div
                      className="h-full rounded-full transition-all duration-500 ease-out"
                      style={{
                        width: `${s.state === 'done' ? 100 : s.pct}%`,
                        background: s.state === 'error' ? 'var(--series-6)' : 'var(--brand)',
                      }}
                    />
                  </div>
                  <div className="hidden w-64 truncate text-xs sm:block" style={{ color: 'var(--text-muted)' }}>
                    {s.state === 'error' ? s.message : s.message || s.state}
                  </div>
                </div>
              ))}
              {current.match_id && (
                <div className="pt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
                  match: {current.match_id}
                  {current.match_id_guessed ? ' (auto-identified from scoreboard)' : ''}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {selected && deliveries.length > 0 && (
        <div className="card p-5">
          <div className="mb-1 flex items-center gap-2">
            <h2 className="font-semibold" style={{ color: 'var(--text-primary)' }}>
              Extracted deliveries
            </h2>
            <span className="badge badge-brand tabular-nums">{deliveries.length}</span>
          </div>
          <p className="mb-3 text-xs" style={{ color: 'var(--text-muted)' }}>
            ✓ = OCR score fully agrees with the recorded ball-by-ball data. Click the play button to review the clip.
          </p>
          {playing && (
            <video
              key={playing}
              src={`/media/${selected}/${playing}`}
              controls
              autoPlay
              className="mb-4 w-full max-w-xl rounded-xl"
              style={{ boxShadow: 'var(--shadow-pop)' }}
            />
          )}
          {viewing?.debug && (
            <div className="mb-4 max-w-2xl">
              {viewing.debug.endsWith('.mp4') ? (
                <video
                  key={viewing.debug}
                  src={`/media/${selected}/${viewing.debug}`}
                  controls
                  autoPlay
                  loop
                  muted
                  className="w-full rounded-xl border"
                  style={{ borderColor: 'var(--grid)' }}
                />
              ) : (
                <img
                  src={`/media/${selected}/${viewing.debug}`}
                  alt="what the models saw"
                  className="w-full rounded-xl border"
                  style={{ borderColor: 'var(--grid)' }}
                />
              )}
              <p className="mt-2 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                <b style={{ color: 'var(--text-primary)' }}>
                  Ball {viewing.over}.{viewing.ball_legal}:
                </b>{' '}
                {viewing.pose_sentence ?? 'The batter was too far from the camera here to read footwork/swing precisely.'}
                {viewing.shot_type ? ` Gemma names the shot: ${viewing.shot_type}.` : ''}
              </p>
            </div>
          )}
          <div className="scroll-slim max-h-96 overflow-y-auto">
            <table className="tbl">
              <thead className="sticky top-0 z-10" style={{ background: 'var(--surface-1)' }}>
                <tr>
                  <th>Ball</th>
                  <th>Batter</th>
                  <th>Bowler</th>
                  <th>Outcome</th>
                  <th>Length</th>
                  <th>Line</th>
                  <th>Shot</th>
                  <th>Footwork</th>
                  <th className="num">Verified</th>
                  <th>Clip</th>
                  <th className="!pr-0">Seen</th>
                </tr>
              </thead>
              <tbody>
                {deliveries.map((d, i) => (
                  <tr key={i}>
                    <td className="tabular-nums" style={{ color: 'var(--text-primary)' }}>
                      {d.over}.{d.ball_legal}
                    </td>
                    <td>{d.batter ?? '—'}</td>
                    <td>{d.bowler ?? '—'}</td>
                    <td>
                      {d.outcome_class === 'W' ? (
                        <span className="font-semibold" style={{ color: 'var(--series-6)' }}>WICKET</span>
                      ) : (
                        (d.outcome_class ?? `+${d.ocr_runs_delta} (OCR)`)
                      )}
                    </td>
                    <td>{d.length_bin ?? '—'}</td>
                    <td>{d.line_bin?.replace('_', ' ') ?? '—'}</td>
                    <td>{d.shot_type ?? '—'}</td>
                    <td>{d.footwork ?? '—'}</td>
                    <td className="num">
                      {d.align_conf >= 1 ? (
                        <IconCheck className="ml-auto text-[15px]" style={{ color: 'var(--brand)' }} />
                      ) : d.align_conf > 0 ? (
                        `${Math.round(d.align_conf * 100)}%`
                      ) : (
                        '—'
                      )}
                    </td>
                    <td>
                      {d.clip && (
                        <button
                          className="flex h-7 w-7 items-center justify-center rounded-full transition-colors duration-100 hover:bg-(--brand-soft)"
                          style={{ color: 'var(--brand)' }}
                          title="play clip"
                          onClick={() => { setViewing(null); setPlaying(d.clip) }}
                        >
                          <IconPlay className="text-[14px]" />
                        </button>
                      )}
                    </td>
                    <td className="!pr-0">
                      {d.debug && (
                        <button
                          className="flex h-7 w-7 items-center justify-center rounded-full transition-colors duration-100 hover:bg-(--brand-soft)"
                          style={{ color: 'var(--text-secondary)' }}
                          title="show what the models saw (masks, skeleton, ball path)"
                          onClick={() => { setPlaying(null); setViewing(d) }}
                        >
                          <IconEye className="text-[15px]" />
                        </button>
                      )}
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
