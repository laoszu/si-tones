import secrets
import time
from utils.config import cfg

TTL = cfg['web']['session_ttl_hours'] * 3600
_sessions: dict[str, dict] = {}   # token -> {uid, dek, exp}  (in memory only: restart = re-login)
_fails: dict[str, list[float]] = {}

def create(uid: int, dek: bytes) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = {'uid': uid, 'dek': dek, 'exp': time.time() + TTL}
    return token

def get(token: str | None):
    s = _sessions.get(token or '')
    if not s:
        return None
    if s['exp'] < time.time():
        _sessions.pop(token, None)
        return None
    return s

def destroy(token: str | None):
    _sessions.pop(token or '', None)

def locked(key: str) -> bool:
    w = cfg['web']
    now = time.time()
    _fails[key] = [t for t in _fails.get(key, []) if now - t < w['lockout_seconds']]
    return len(_fails[key]) >= w['max_login_attempts']

def fail(key: str):
    _fails.setdefault(key, []).append(time.time())

def clear(key: str):
    _fails.pop(key, None)
