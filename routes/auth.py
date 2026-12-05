import re
import sqlite3
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from utils import crypto, db, sessions
from utils.config import cfg

router = APIRouter()
COOKIE = 'sitone_session'
W = cfg['web']
USERNAME_RE = re.compile(r'^[A-Za-z0-9_.-]{3,32}$')


class Credentials(BaseModel):
    username: str
    password: str


def _set_cookie(resp: Response, req: Request, token: str):
    resp.set_cookie(COOKIE, token, max_age=sessions.TTL, httponly=True, samesite='strict',
                    secure=req.url.scheme == 'https', path='/')


def current_session(req: Request) -> dict:
    """Dependency: returns {'uid', 'dek', 'exp'} or 401."""
    s = sessions.get(req.cookies.get(COOKIE))
    if not s:
        raise HTTPException(401, 'Not logged in')
    return s


@router.post('/auth/register')
def register(c: Credentials, req: Request, resp: Response):
    if not USERNAME_RE.match(c.username):
        raise HTTPException(400, 'Username: 3-32 chars, letters, digits, _ . -')
    if len(c.password) < W['min_password_len']:
        raise HTTPException(400, f"Password must be at least {W['min_password_len']} characters")
    acct = crypto.new_account(c.password)
    try:
        with db.connect() as con:
            cur = con.execute('INSERT INTO users(username, salt, verifier, wrapped_dek) VALUES (?,?,?,?)',
                              (c.username, acct['salt'], acct['verifier'], acct['wrapped_dek']))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, 'Username already taken')
    _set_cookie(resp, req, sessions.create(uid, acct['dek']))
    return {'username': c.username}


@router.post('/auth/login')
def login(c: Credentials, req: Request, resp: Response):
    key = f"{c.username.lower()}|{req.client.host if req.client else ''}"
    if sessions.locked(key):
        raise HTTPException(429, 'Too many attempts, try again later')
    with db.connect() as con:
        row = con.execute('SELECT * FROM users WHERE username = ?', (c.username,)).fetchone()
    # run the KDF even for unknown users so timing does not reveal which usernames exist
    if row:
        dek = crypto.unlock(c.password, row['salt'], row['verifier'], row['wrapped_dek'])
    else:
        crypto._derive(c.password, b'\0' * 16)
        dek = None
    if dek is None:
        sessions.fail(key)
        raise HTTPException(401, 'Invalid username or password')
    sessions.clear(key)
    _set_cookie(resp, req, sessions.create(row['id'], dek))
    return {'username': row['username']}


@router.post('/auth/logout')
def logout(req: Request, resp: Response):
    sessions.destroy(req.cookies.get(COOKIE))
    resp.delete_cookie(COOKIE, path='/')
    return {'ok': True}


@router.get('/auth/me')
def me(s: dict = Depends(current_session)):
    with db.connect() as con:
        row = con.execute('SELECT username FROM users WHERE id = ?', (s['uid'],)).fetchone()
    if not row:
        raise HTTPException(401, 'Not logged in')
    return {'username': row['username']}
