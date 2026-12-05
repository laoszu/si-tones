import { useState, useRef, useCallback, useEffect } from 'react'
import { api } from '../lib/api'
import { startRecorder } from '../lib/wav'
import Result from '../components/Result'
import './Home.css'

export default function Home({ onSaved }) {
  const [file, setFile] = useState(null)
  const [source, setSource] = useState('upload')
  const [audioUrl, setAudioUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [prompts, setPrompts] = useState([])
  const [promptId, setPromptId] = useState('')
  const [scoreIt, setScoreIt] = useState(true)
  const [recording, setRecording] = useState(false)
  const [secs, setSecs] = useState(0)
  const inputRef = useRef(null)
  const recRef = useRef(null)

  useEffect(() => {
    api.prompts().then((p) => { setPrompts(p); setPromptId(p[0]?.id ?? '') }).catch(() => {})
    return () => recRef.current?.cancel()
  }, [])

  useEffect(() => {
    if (!recording) return
    const t = setInterval(() => setSecs((s) => s + 1), 1000)
    return () => clearInterval(t)
  }, [recording])

  const prompt = prompts.find((p) => p.id === promptId)

  const handleFile = (f, src = 'upload') => {
    if (!f) return
    setFile(f); setSource(src)
    setScoreIt(src === 'record')   // an uploaded file usually isn't the draft text
    setAudioUrl(URL.createObjectURL(f))
    setResult(null); setError(null)
  }

  const handleDrop = useCallback((e) => {
    e.preventDefault(); setDragging(false)
    handleFile(e.dataTransfer.files[0])
  }, [])

  const toggleRecord = async () => {
    setError(null)
    if (!recording) {
      try {
        recRef.current = await startRecorder()
        setSecs(0); setRecording(true)
      } catch { setError('Microphone unavailable or permission denied') }
      return
    }
    setRecording(false)
    try {
      const blob = await recRef.current.stop()
      recRef.current = null
      const stamp = new Date().toISOString().slice(0, 16).replace('T', ' ')
      handleFile(new File([blob], `${prompt?.title ?? 'Recording'} ${stamp}.wav`, { type: 'audio/wav' }), 'record')
    } catch { setError('Could not process the recording') }
  }

  const handleSubmit = async () => {
    if (!file) return
    setLoading(true); setError(null); setResult(null)
    try {
      setResult(await api.upload(file, { source, promptId: scoreIt ? promptId : '' }))
      onSaved?.()
    } catch (e) { setError(e.message) } finally { setLoading(false) }
  }

  const mm = String(Math.floor(secs / 60)).padStart(2, '0'), ss = String(secs % 60).padStart(2, '0')

  return (
    <div className="main">
      {prompt && (
        <section className="prompt-card">
          <div className="prompt-head">
            <span className="trans-label">Text to read · draft</span>
            <select value={promptId} onChange={(e) => setPromptId(e.target.value)} className="prompt-select">
              {prompts.map((p) => <option key={p.id} value={p.id}>{p.level} · {p.title}</option>)}
            </select>
          </div>
          <p className="prompt-text">{prompt.text}</p>
          <p className="prompt-pinyin">{prompt.pinyin}</p>
          <p className="prompt-en">{prompt.en}</p>
        </section>
      )}

      <div className="rec-row">
        <button className={`btn-rec ${recording ? 'on' : ''}`} onClick={toggleRecord} disabled={loading}>
          <span className="rec-dot" /> {recording ? `Stop  ${mm}:${ss}` : 'Record'}
        </button>
        <span className="drop-hint">or upload a file</span>
      </div>

      <div
        className={`dropzone ${dragging ? 'dragover' : ''} ${file ? 'has-file' : ''}`}
        onClick={() => inputRef.current.click()}
        onDrop={handleDrop}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
      >
        <input ref={inputRef} type="file" accept=".wav,.mp3,.flac"
          onChange={(e) => handleFile(e.target.files[0])} style={{ display: 'none' }} />
        {file ? (
          <div className="file-info">
            <span className="file-name">{file.name}</span>
            <span className="file-size">{(file.size / 1024).toFixed(1)} KB</span>
          </div>
        ) : (
          <div className="drop-prompt">
            <span className="drop-text">Drop audio file here</span>
            <span className="drop-hint">.wav · .mp3 · .flac</span>
          </div>
        )}
      </div>

      {audioUrl && <audio controls src={audioUrl} className="player" />}

      {file && prompt && (
        <label className="score-toggle">
          <input type="checkbox" checked={scoreIt} onChange={(e) => setScoreIt(e.target.checked)} />
          Score against the text above (CER, red/green syllables)
        </label>
      )}

      <button className="btn-transcribe" onClick={handleSubmit} disabled={!file || loading || recording}>
        {loading ? <><span className="spinner" /> Processing…</> : '转录  Transcribe & save'}
      </button>

      {error && <div className="error-box">{error}</div>}
      {result && <Result result={result} />}
    </div>
  )
}
