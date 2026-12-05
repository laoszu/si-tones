import json
import threading
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse

from inference.inference import run_inference
from routes.auth import current_session
from utils import crypto, db
from utils.config import cfg
from utils.cer import reference_syllables, score
from utils.prompts import PROMPTS, all_prompts

router = APIRouter()
_infer_lock = threading.Lock()   # one model instance, serialise inference
MAX_BYTES = cfg['web']['max_upload_mb'] * 1024 * 1024

def _aad(rec_id: str, kind: str) -> bytes:
    return f'{rec_id}:{kind}'.encode()

def _write_blob(rec_id, kind, dek, data: bytes):
    with open(db.blob_path(rec_id, kind), 'wb') as f:
        f.write(crypto.encrypt(dek, data, _aad(rec_id, kind)))

def _read_blob(rec_id, kind, dek) -> bytes:
    try:
        with open(db.blob_path(rec_id, kind), 'rb') as f:
            return crypto.decrypt(dek, f.read(), _aad(rec_id, kind))
    except FileNotFoundError:
        raise HTTPException(404, 'Not found')

def _row(rec_id, s):
    with db.connect() as con:
        row = con.execute('SELECT * FROM recordings WHERE id = ? AND user_id = ?', (rec_id, s['uid'])).fetchone()
    if not row:
        raise HTTPException(404, 'Not found')
    return row

def _meta(row, dek) -> dict:
    m = json.loads(crypto.decrypt(dek, row['meta'], _aad(row['id'], 'meta')))
    return {'id': row['id'], 'created_at': row['created_at'], **m}


def _score(ref_text: str, trans: str) -> dict:
    chars, ref = reference_syllables(ref_text)
    hyp = [] if trans == '(blank)' else trans.split()
    sc = score(ref, hyp)
    hanzi = iter(chars)
    # one token per alignment step: reference-side steps carry their hanzi, extra syllables dont
    sc['tokens'] = [{'op': op, 'ref': r, 'hyp': h, 'hanzi': next(hanzi) if r is not None else None}
                    for op, r, h in sc.pop('ops')]
    return sc

@router.get('/prompts')
def prompts(_: dict = Depends(current_session)):
    return all_prompts()

@router.get('/recordings')
def list_recordings(s: dict = Depends(current_session)):
    with db.connect() as con:
        rows = con.execute('SELECT * FROM recordings WHERE user_id = ? ORDER BY created_at DESC, rowid DESC', (s['uid'],)).fetchall()
    return [_meta(r, s['dek']) for r in rows]

@router.post('/recordings')
def create_recording(audio: UploadFile = File(...), name: str = Form(''), source: str = Form('upload'),
                     prompt_id: str = Form(''), s: dict = Depends(current_session)):
    data = audio.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large (max {cfg['web']['max_upload_mb']} MB)")
    if not data:
        raise HTTPException(400, 'Empty file')
    ref_text = next((p['text'] for p in PROMPTS if p['id'] == prompt_id), '')
    try:
        with _infer_lock:
            result = run_inference(data, ref_text)
    except Exception:
        raise HTTPException(422, 'Could not decode or process this audio file')

    rec_id = uuid.uuid4().hex
    dek = s['dek']
    meta = {
        'name': (name or audio.filename or 'Recording').strip()[:120],
        'source': 'record' if source == 'record' else 'upload',
        'prompt_id': prompt_id[:40],
        'trans': result['trans'],
        'content_type': audio.content_type or 'application/octet-stream',
    }
    if ref_text:
        meta['score'] = _score(ref_text, result['trans'])
    _write_blob(rec_id, 'audio', dek, data)
    _write_blob(rec_id, 'viz', dek, json.dumps({'pitch': result['pitch'], 'mel': result['mel']}).encode())
    with db.connect() as con:
        con.execute('INSERT INTO recordings(id, user_id, meta, created_at) VALUES (?,?,?,?)',
                    (rec_id, s['uid'], crypto.encrypt(dek, json.dumps(meta).encode(), _aad(rec_id, 'meta')),
                     datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')))
    return {'id': rec_id, 'created_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'), **meta,
            'pitch': result['pitch'], 'mel': result['mel']}

@router.get('/recordings/{rec_id}')
def get_recording(rec_id: str, s: dict = Depends(current_session)):
    row = _row(rec_id, s)
    viz = json.loads(_read_blob(rec_id, 'viz', s['dek']))
    return {**_meta(row, s['dek']), **viz}

@router.get('/recordings/{rec_id}/audio')
def get_audio(rec_id: str, s: dict = Depends(current_session)):
    row = _row(rec_id, s)
    m = _meta(row, s['dek'])
    return Response(_read_blob(rec_id, 'audio', s['dek']), media_type=m['content_type'],
                    headers={'Cache-Control': 'private, no-store'})

@router.delete('/recordings/{rec_id}')
def delete_recording(rec_id: str, s: dict = Depends(current_session)):
    _row(rec_id, s)
    import os
    with db.connect() as con:
        con.execute('DELETE FROM recordings WHERE id = ? AND user_id = ?', (rec_id, s['uid']))
    for kind in ('audio', 'viz'):
        try:
            os.unlink(db.blob_path(rec_id, kind))
        except FileNotFoundError:
            pass
    return {'ok': True}
