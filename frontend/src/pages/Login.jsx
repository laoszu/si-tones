import { useState } from 'react'
import { api } from '../lib/api'
import './Auth.css'

export default function Login({ onAuth }) {
  const [mode, setMode] = useState('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true); setError(null)
    try {
      const fn = mode === 'login' ? api.login : api.register
      onAuth((await fn(username, password)).username)
    } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  return (
    <form className="auth-card" onSubmit={submit}>
      <h2 className="auth-title">{mode === 'login' ? '登录  Log in' : '注册  Sign up'}</h2>
      <label>Username
        <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required minLength={3} />
      </label>
      <label>Password
        <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
          autoComplete={mode === 'login' ? 'current-password' : 'new-password'} required minLength={8} />
      </label>
      {mode === 'register' && (
        <p className="auth-note">
          Your recordings and transcriptions are encrypted with a key derived from your password.
          If you forget the password, your data cannot be recovered.
        </p>
      )}
      {error && <div className="error-box">{error}</div>}
      <button className="btn-transcribe" disabled={busy}>{busy ? 'Please wait…' : mode === 'login' ? 'Log in' : 'Create account'}</button>
      <button type="button" className="link-btn" onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setError(null) }}>
        {mode === 'login' ? 'No account? Sign up' : 'Have an account? Log in'}
      </button>
    </form>
  )
}
