import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import Home from './pages/Home'
import BatterProfile from './pages/BatterProfile'
import BowlerProfile from './pages/BowlerProfile'
import MatchupExplorer from './pages/MatchupExplorer'
import VideoIngest from './pages/VideoIngest'
import CountryPlayers from './pages/CountryPlayers'
import Logo from './components/Logo'
import { IconHome, IconUsers, IconVersus, IconVideo } from './components/Icons'

const NAV = [
  { to: '/', label: 'Overview', icon: IconHome, end: true },
  { to: '/country/Bangladesh', label: 'Bangladesh', icon: IconUsers, end: false },
  { to: '/matchups', label: 'Matchups', icon: IconVersus, end: false },
  { to: '/videos', label: 'Video', icon: IconVideo, end: false },
]

const IS_DEMO = import.meta.env.VITE_DEMO === '1'

// Static snapshot: only the players captured by scripts/build_demo_fixtures.py
// have data. Say so, so an empty profile reads as a demo limit and not a bug.
function DemoBanner() {
  return (
    <div
      className="border-b px-4 py-2 text-center text-xs sm:px-6"
      style={{
        borderColor: 'var(--border-soft)',
        background: 'var(--surface-2, #f4f6f5)',
        color: 'var(--text-muted)',
      }}
    >
      Static demo — a snapshot of real output, no backend attached. Featured players
      (Shakib, Liton, Tamim, Kohli, Mustafizur, Bumrah, Rashid) have full profiles;
      others open empty. Video upload is disabled.{' '}
      <a
        className="underline"
        href="https://github.com/mubinui/cricket-entrophy-analysis"
        target="_blank"
        rel="noreferrer"
      >
        Source
      </a>
    </div>
  )
}

export default function App() {
  const location = useLocation()
  return (
    <div className="min-h-dvh">
      {IS_DEMO && <DemoBanner />}
      <header
        className="glass sticky top-0 z-40 border-b"
        style={{ borderColor: 'var(--border-soft)' }}
      >
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" aria-label="Cricket Entropy — home">
            <Logo />
          </Link>
          <nav className="flex items-center gap-1">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink key={to} to={to} end={end} className="navlink">
                <Icon className="text-[17px]" />
                <span className="hidden sm:inline">{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>
      </header>

      <main key={location.pathname} className="page-enter mx-auto max-w-7xl px-4 py-8 sm:px-6">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/batter/:id" element={<BatterProfile />} />
          <Route path="/bowler/:id" element={<BowlerProfile />} />
          <Route path="/matchups" element={<MatchupExplorer />} />
          <Route path="/videos" element={<VideoIngest />} />
          <Route path="/country/:country" element={<CountryPlayers />} />
        </Routes>
      </main>

      <footer className="border-t" style={{ borderColor: 'var(--border-soft)' }}>
        <div
          className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-5 text-xs sm:px-6"
          style={{ color: 'var(--text-muted)' }}
        >
          <span>Cricket Entropy — player intelligence for talent selection</span>
          <span>Built for the Bangladesh Cricket Board · data via Cricsheet</span>
        </div>
      </footer>
    </div>
  )
}
