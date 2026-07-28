// Flat 2D brand mark: cricket ball roundel with seam + rising signal bars —
// ball for the sport, bars for the analytics. Colors track the brand tokens.

export function LogoMark({ size = 34 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <circle cx="16" cy="16" r="15" fill="var(--brand)" />
      <path
        d="M6 26.5 A 27 27 0 0 0 26.5 6"
        stroke="var(--brand-ink)"
        strokeWidth="2.6"
        fill="none"
        opacity="0.9"
      />
      <path
        d="M3.6 22.4 A 27 27 0 0 0 22.4 3.6"
        stroke="var(--brand-ink)"
        strokeWidth="1.1"
        strokeDasharray="0.2 2.6"
        strokeLinecap="round"
        fill="none"
        opacity="0.75"
      />
      <g fill="var(--brand-ink)">
        <rect x="10.4" y="17.5" width="2.6" height="5" rx="1.3" />
        <rect x="14.7" y="14.5" width="2.6" height="8" rx="1.3" />
        <rect x="19" y="11" width="2.6" height="11.5" rx="1.3" opacity="0.85" />
      </g>
    </svg>
  )
}

export default function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark />
      <div className="leading-tight">
        <div className="text-[15px] font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>
          Cricket Entropy
        </div>
        <div className="text-[10px] font-semibold uppercase tracking-[0.14em]" style={{ color: 'var(--brand)' }}>
          Player Intelligence
        </div>
      </div>
    </div>
  )
}
