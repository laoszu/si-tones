import './Result.css'

const pct = (x) => `${x.toFixed(1)}%`

function Score({ score }) {
  const stats = [
    ['correct', score.correct, 'ok'],
    ['incorrect', score.substituted, 'bad'],
    ['missing', score.missing, 'bad'],
    ['extra', score.extra, 'bad'],
  ]
  return (
    <div className="score-block">
      <div className="score-head">
        <div className="cer"><b>{pct(score.cer)}</b><span>CER · (S + D + I) / N</span></div>
        <div className="score-stats">
          {stats.map(([label, n, kind]) => (
            <div key={label} className={`stat-chip ${kind}`}><b>{n}</b><span>{label}</span></div>
          ))}
          <div className="stat-chip"><b>{score.n_ref}</b><span>reference syllables</span></div>
        </div>
      </div>
      {score.tone_only > 0 && (
        <p className="score-note">{score.tone_only} of {score.substituted} incorrect syllables had the right sound but the wrong tone.</p>
      )}
      <div className="syl-row">
        {score.tokens.map((t, i) => {
          const ok = t.op === 'correct'
          return (
            <div key={i} className={`syl ${ok ? 'ok' : 'bad'} ${t.op}`}
              title={ok ? 'correct' : t.op === 'sub' ? `expected ${t.ref}, heard ${t.hyp}` : t.op === 'del' ? `missing: ${t.ref}` : `extra: ${t.hyp}`}>
              <span className="syl-hanzi">{t.hanzi ?? '·'}</span>
              <span className="syl-mark">{ok ? '✓' : t.op === 'ins' ? '+' : '✗'}</span>
              <span className="syl-py">{t.ref ?? t.hyp}</span>
              <span className="syl-heard">{t.op === 'sub' ? t.hyp : t.op === 'del' ? '—' : '\u00a0'}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export default function Result({ result }) {
  const { trans, mel, score } = result
  const pitch = result.pitch ?? result.wav   // `wav` = older recordings (plain waveform + F0 plot)
  return (
    <div className="result-panel">
      <div className="trans-block">
        <span className="trans-label">Transcription</span>
        <p className="trans-text">{trans || <span style={{ color: 'var(--muted)' }}>(empty response)</span>}</p>
      </div>
      {score
        ? <Score score={score} />
        : <p className="score-note">No reference text selected, so there is no CER. Pick a text to read when recording to get one.</p>}
      {pitch && (
        <div className="viz-block">
          <span className="viz-label">Spectrogram + pYIN pitch (F₀) by syllable</span>
          <img src={`data:image/png;base64,${pitch}`} alt="spectrogram with pYIN pitch contour" className="viz-img" />
        </div>
      )}
      {mel && (
        <div className="viz-block">
          <span className="viz-label">Mel Spectrogram (model input)</span>
          <img src={`data:image/png;base64,${mel}`} alt="mel spectrogram" className="viz-img" />
        </div>
      )}
    </div>
  )
}
