import os
import sys
import tempfile

import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torchaudio
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from models.confromer.conformer import Conformer
from utils.tokenizer import Tokenizer
from utils.config import cfg, resolve

import librosa
import numpy as np

INF = cfg['inference']
HOP = int(cfg['sample_rate'] * cfg['hop_ms'] / 1000)

def preprocess(audio_path, sample_rate, n_mels):
    waveform, sr = sf.read(audio_path, always_2d=True)
    waveform = waveform.mean(axis=1)

    if sr != sample_rate:
        import librosa
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate

    waveform_t = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=cfg['n_fft'],
        hop_length=HOP,
        n_mels=n_mels,
    )(waveform_t).squeeze(0).T

    # must match training (processing/preprocessing.py, aishell_dataset.py): log-mel, no normalisation
    mel = torch.log(mel + cfg['log_eps'])
    return mel, waveform_t, sr

def greedy_decode(lp, length, blank_id):
    raw_ids = lp.argmax(dim=-1)
    collapsed, prev = [], None
    for idx in raw_ids[:length].tolist():
        if idx != prev and idx != blank_id:
            collapsed.append(idx)
        prev = idx
    return collapsed, raw_ids

def to_b64(fig, dpi=None):
    buff = io.BytesIO()
    fig.savefig(buff, format='png', dpi=dpi or INF['dpi'], bbox_inches='tight')
    buff.seek(0)
    plt.close(fig)
    return base64.b64encode(buff.read()).decode('utf-8')


def extract_pitch(waveform_np, sr, hop_length=HOP):
    f0 = librosa.yin(
        waveform_np,
        fmin=librosa.note_to_hz(INF['pitch_fmin']),
        fmax=librosa.note_to_hz(INF['pitch_fmax']),
        sr=sr,
        hop_length=hop_length,
    )

    f0[f0 < INF['pitch_floor']] = np.nan
    return f0

_model = None
_tokenizer = None
_dev = None

def load_model():
    global _model, _tokenizer, _dev

    _dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    _tokenizer = Tokenizer()
    _tokenizer.load_vocab(resolve(cfg['vocab_path']))

    ckpt_path = resolve(cfg['best_checkpoint'])
    ckpt = torch.load(ckpt_path, map_location=_dev, weights_only=False)

    _model = Conformer(
        input_dim=cfg['n_mels'],
        d_model=cfg['d_model'],
        num_heads=cfg['num_heads'],
        ffn_dim=cfg['ffn_dim'],
        num_layers=cfg['num_layers'],
        conv_kernel=cfg['conv_kernel'],
        dropout=cfg['dropout'],
        vocab_size=len(_tokenizer),
    ).to(_dev)
    _model.load_state_dict(ckpt['model'])
    _model.eval()

def tone_plot(audio_bytes, predicted, reference):
    """Spectrogram with pYIN F0 contour and per-syllable tone colouring (base64 PNG, or None)."""
    from utils.cer import base_and_tone
    from utils.visualise_tones import visualize_tones

    labels = None
    if not reference:   # no reference text: label the syllables with the model's own prediction
        syls = predicted.split()
        if not syls:
            return None
        labels = (syls, [base_and_tone(x)[0] for x in syls], [base_and_tone(x)[1] for x in syls])

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        fig, = visualize_tones(path, reference, labels=labels, spectrogram_only=True)
        return to_b64(fig, cfg['tones']['plot']['dpi'] // 2)
    except Exception as e:
        print('tone plot failed:', repr(e))
        return None
    finally:
        os.unlink(path)

def run_inference(audio_bytes: bytes, reference: str = '') -> dict:
    # reference: hanzi text the user was supposed to read (optional); used for syllable segmentation
    if _model is None:
        load_model()

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        mel, waveform, sr = preprocess(tmp_path, cfg['sample_rate'], cfg['n_mels'])
    finally:
        os.unlink(tmp_path)

    mels = mel.unsqueeze(0).to(_dev)
    mel_lengths = torch.tensor([mel.size(0)]).to(_dev)

    with torch.no_grad():
        log_probs = _model(mels, mel_lengths)

    blank_id = _tokenizer.char_to_id[_tokenizer.blank_token]
    collapsed, _ = greedy_decode(log_probs[0], mel_lengths[0].item(), blank_id)
    predicted = _tokenizer.decode(collapsed)

    pitch_img = tone_plot(audio_bytes, predicted, reference)

    fig, ax = plt.subplots(figsize=INF['figsize'])
    ax.imshow(mel.T.numpy(), aspect='auto', origin='lower', cmap='viridis')
    ax.set_title('Mel spectrogram')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Mel bin')
    mel_img = to_b64(fig)


    return {
        "trans": predicted if predicted else '(blank)',
        "pitch": pitch_img,
        "mel": mel_img
    }