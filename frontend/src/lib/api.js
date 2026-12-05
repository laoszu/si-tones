async function request(path, opts = {}) {
  const res = await fetch('/api' + path, { credentials: 'same-origin', ...opts })
  if (!res.ok) {
    let msg = `Server error: ${res.status}`
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : msg } catch { /* ignore */ }
    const err = new Error(msg)
    err.status = res.status
    throw err
  }
  return res.json()
}

const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  me: () => request('/auth/me'),
  login: (username, password) => request('/auth/login', json({ username, password })),
  register: (username, password) => request('/auth/register', json({ username, password })),
  logout: () => request('/auth/logout', { method: 'POST' }),
  prompts: () => request('/prompts'),
  recordings: () => request('/recordings'),
  recording: (id) => request(`/recordings/${id}`),
  audioUrl: (id) => `/api/recordings/${id}/audio`,
  remove: (id) => request(`/recordings/${id}`, { method: 'DELETE' }),
  upload: (file, { name, source, promptId }) => {
    const form = new FormData()
    form.append('audio', file)
    form.append('name', name || file.name)
    form.append('source', source)
    if (promptId) form.append('prompt_id', promptId)
    return request('/recordings', { method: 'POST', body: form })
  },
}
