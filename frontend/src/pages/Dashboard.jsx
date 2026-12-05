import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import Result from '../components/Result'
import './Dashboard.css'

export default function Dashboard({ username, refreshKey, onNew }) {
  const [items, setItems] = useState(null)
  const [error, setError] = useState(null)
  const [openId, setOpenId] = useState(null)
  const [detail, setDetail] = useState(null)

  const load = () => api.recordings().then(setItems).catch((e) => setError(e.message))
  useEffect(() => { load() }, [refreshKey])

  const open = async (id) => {
    if (openId === id) { setOpenId(null); setDetail(null); return }
    setOpenId(id); setDetail(null)
    try { setDetail(await api.recording(id)) } catch (e) { setError(e.message) }
  }

  const remove = async (id) => {
    if (!window.confirm('Delete this recording permanently?')) return
    try { await api.remove(id); if (openId === id) { setOpenId(null); setDetail(null) }; load() } catch (e) { setError(e.message) }
  }

  const today = new Date().toISOString().slice(0, 10)
  const stats = items && {
    total: items.length,
    recorded: items.filter((i) => i.source === 'record').length,
    today: items.filter((i) => i.created_at.startsWith(today)).length,
  }

  return (
    <div className="main">
      <div className="dash-hello">
        <h2 className="dash-title">你好, {username}</h2>
        <button className="btn-transcribe" onClick={onNew}>＋ New recording</button>
      </div>

      {stats && (
        <div className="stats">
          <div className="stat"><b>{stats.total}</b><span>recordings</span></div>
          <div className="stat"><b>{stats.recorded}</b><span>recorded in app</span></div>
          <div className="stat"><b>{stats.today}</b><span>today</span></div>
        </div>
      )}

      {error && <div className="error-box">{error}</div>}
      {items && items.length === 0 && <p className="empty">No recordings yet. Read a draft text aloud or upload a file to get started.</p>}

      <ul className="rec-list">
        {items?.map((r) => (
          <li key={r.id} className="rec-item">
            <div className="rec-top" onClick={() => open(r.id)}>
              <div className="rec-info">
                <span className="rec-name">{r.name}</span>
                <span className="rec-meta">{r.created_at.slice(0, 16)} UTC · {r.source}</span>
                <span className="rec-trans">{r.trans}</span>
              </div>
              <button className="icon-btn" title="Delete" onClick={(e) => { e.stopPropagation(); remove(r.id) }}>✕</button>
            </div>
            {openId === r.id && (
              <div className="rec-detail">
                <audio controls src={api.audioUrl(r.id)} className="player" />
                {detail ? <Result result={detail} /> : <span className="drop-hint">Loading…</span>}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
