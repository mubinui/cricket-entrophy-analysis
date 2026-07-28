import { useEffect, useRef, useState } from 'react'
import { api, type PlayerSearchRow } from '../api/client'
import { IconSearch } from './Icons'

export default function PlayerSearch({
  role,
  onPick,
  placeholder,
}: {
  role: 'batter' | 'bowler'
  onPick: (row: PlayerSearchRow) => void
  placeholder?: string
}) {
  const [q, setQ] = useState('')
  const [rows, setRows] = useState<PlayerSearchRow[]>([])
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (q.length < 2) {
      setRows([])
      return
    }
    const t = setTimeout(() => {
      api
        .search(q, role)
        .then((r) => {
          setRows(r.slice(0, 8))
          setOpen(true)
        })
        .catch(() => setRows([]))
    }, 200)
    return () => clearTimeout(t)
  }, [q, role])

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  return (
    <div ref={box} className="relative">
      <IconSearch
        className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-[16px]"
        style={{ color: 'var(--text-muted)' }}
      />
      <input
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onFocus={() => rows.length && setOpen(true)}
        placeholder={placeholder ?? `Search ${role}s…`}
        className="input w-full py-2.5 pl-10 pr-4 text-sm"
      />
      {open && rows.length > 0 && (
        <ul
          className="card absolute z-20 mt-2 w-full overflow-hidden py-1"
          style={{ boxShadow: 'var(--shadow-pop)' }}
        >
          {rows.map((r) => (
            <li key={r.player_id}>
              <button
                className="w-full px-4 py-2 text-left transition-colors duration-100 hover:bg-(--brand-softer)"
                onClick={() => {
                  setOpen(false)
                  setQ('')
                  onPick(r)
                }}
              >
                <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
                  {r.name}
                </span>
                <span className="ml-2 text-sm" style={{ color: 'var(--text-muted)' }}>
                  {r.full_name ?? ''} · {r.balls.toLocaleString()} balls
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
