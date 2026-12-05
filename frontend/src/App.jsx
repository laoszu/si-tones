import { useEffect, useState } from 'react'
import './App.css'
import { api } from './lib/api'
import Home from './pages/Home'
import About from './pages/About'
import Login from './pages/Login'
import Dashboard from './pages/Dashboard'

const PATHS = { dashboard: '/', record: '/record', about: '/about' }
const fromPath = () => Object.keys(PATHS).find((k) => PATHS[k] === window.location.pathname) ?? 'dashboard'

export default function App() {
  const [user, setUser] = useState(undefined) // undefined = checking, null = logged out
  const [tab, setTab] = useState(fromPath())
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    api.me().then((u) => setUser(u.username)).catch(() => setUser(null))
    const onPop = () => setTab(fromPath())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const navigate = (t) => { window.history.pushState({}, '', PATHS[t]); setTab(t) }
  const logout = async () => { await api.logout().catch(() => {}); setUser(null); navigate('dashboard') }

  const tabs = user ? ['dashboard', 'record', 'about'] : ['about']
  const labels = { dashboard: 'Dashboard', record: 'Record', about: 'About' }

  let body
  if (user === undefined) body = null
  else if (!user && tab !== 'about') body = <Login onAuth={setUser} />
  else if (tab === 'about') body = <About />
  else if (tab === 'record') body = <Home onSaved={() => setRefreshKey((k) => k + 1)} />
  else body = <Dashboard username={user} refreshKey={refreshKey} onNew={() => navigate('record')} />

  return (
    <div className="shell">
      <header className="header">
        <div className="logo-mark">四</div>
        <div className="header-text">
          <h1 className="site-title">Si Tone</h1>
          <p className="site-sub">Mandarin Speech Recognition</p>
        </div>
        <nav className="nav">
          {tabs.map((t) => (
            <button key={t} className={`nav-btn ${tab === t ? 'active' : ''}`} onClick={() => navigate(t)}>{labels[t]}</button>
          ))}
          {user && <button className="nav-btn" onClick={logout} title={user}>Log out</button>}
        </nav>
      </header>

      {body}

      <footer className="footer">© 2026 Oliwia Pawelec (程安蕙) :3</footer>
    </div>
  )
}
