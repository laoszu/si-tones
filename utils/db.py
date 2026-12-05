import os
import sqlite3
from contextlib import contextmanager
from utils.config import cfg, ROOT

DATA_DIR = os.path.join(ROOT, os.environ.get('SITONE_DATA_DIR', cfg['web']['data_dir']))
BLOB_DIR = os.path.join(DATA_DIR, 'blobs')
DB_PATH = os.path.join(DATA_DIR, 'app.db')

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
    salt BLOB NOT NULL,
    verifier BLOB NOT NULL,
    wrapped_dek BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    meta BLOB NOT NULL,          -- encrypted JSON: name, source, transcription, prompt_id
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_rec_user ON recordings(user_id, created_at);
"""

def init():
    os.makedirs(BLOB_DIR, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)

@contextmanager
def connect():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA foreign_keys = ON')
    try:
        yield c
        c.commit()
    finally:
        c.close()

def blob_path(rec_id: str, kind: str) -> str:
    return os.path.join(BLOB_DIR, f'{rec_id}.{kind}')
