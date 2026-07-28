export default function StatTile({
  label,
  value,
  sub,
  accent = false,
}: {
  label: string
  value: string | number
  sub?: string
  accent?: boolean
}) {
  return (
    <div
      className="card relative overflow-hidden px-5 py-4"
      style={accent ? { borderColor: 'var(--brand-border)', background: 'var(--brand-softer)' } : undefined}
    >
      <div className="stat-label">{label}</div>
      <div
        className="mt-1.5 text-3xl font-semibold tracking-tight tabular-nums"
        style={{ color: accent ? 'var(--brand)' : 'var(--text-primary)' }}
      >
        {value}
      </div>
      {sub && (
        <div className="mt-1 text-xs leading-snug" style={{ color: 'var(--text-muted)' }}>
          {sub}
        </div>
      )}
    </div>
  )
}
