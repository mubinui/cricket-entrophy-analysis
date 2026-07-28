import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import './index.css'
import App from './App.tsx'
import { installDemoFetch } from './demo/demoFetch.ts'

// Static-fixture mode for the GitHub Pages demo; no-op in normal builds.
if (import.meta.env.VITE_DEMO === '1') installDemoFetch()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* BASE_URL is '/' locally and '/cricket-entrophy-analysis/' on Pages. */}
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <App />
    </BrowserRouter>
  </StrictMode>,
)
