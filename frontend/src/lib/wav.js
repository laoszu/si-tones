// Record from the mic and encode as 16-bit mono WAV (the backend decodes WAV/FLAC/MP3 only,
// browsers' MediaRecorder produces webm/ogg). Uses MediaRecorder + decodeAudioData, then re-encodes.
export async function startRecorder() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false },
  })
  const rec = new MediaRecorder(stream)
  const chunks = []
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data)
  rec.start()

  return {
    stream,
    stop: () => new Promise((resolve, reject) => {
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        try {
          const buf = await new Blob(chunks).arrayBuffer()
          const ctx = new AudioContext({ sampleRate: 16000 })
          const audio = await ctx.decodeAudioData(buf)
          await ctx.close()
          resolve(encodeWav(audio.getChannelData(0), audio.sampleRate))
        } catch (e) { reject(e) }
      }
      rec.stop()
    }),
    cancel: () => { rec.onstop = null; if (rec.state !== 'inactive') rec.stop(); stream.getTracks().forEach((t) => t.stop()) },
  }
}

function encodeWav(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2))
  const str = (o, s) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)))
  str(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ')
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true)
  str(36, 'data'); view.setUint32(40, samples.length * 2, true)
  samples.forEach((x, i) => {
    const v = Math.max(-1, Math.min(1, x))
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true)
  })
  return new Blob([view], { type: 'audio/wav' })
}
