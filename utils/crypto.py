import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.exceptions import InvalidTag
from utils.config import cfg

W = cfg['web']

def _derive(password: str, salt: bytes) -> tuple[bytes, bytes]:
    key = Scrypt(salt=salt, length=64, n=W['scrypt_n'], r=W['scrypt_r'], p=W['scrypt_p']).derive(password.encode())
    return key[:32], key[32:]

def new_account(password: str) -> dict:
    salt = os.urandom(16)
    verifier, kek = _derive(password, salt)
    dek = AESGCM.generate_key(256)
    return {'salt': salt, 'verifier': verifier, 'wrapped_dek': encrypt(kek, dek), 'dek': dek}

def unlock(password: str, salt: bytes, verifier: bytes, wrapped_dek: bytes) -> bytes | None:
    import hmac
    v, kek = _derive(password, salt)
    
    if not hmac.compare_digest(v, verifier):
        return None
    try:
        return decrypt(kek, wrapped_dek)
    except InvalidTag:
        return None

def encrypt(key: bytes, data: bytes, aad: bytes = b'') -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, data, aad)

def decrypt(key: bytes, blob: bytes, aad: bytes = b'') -> bytes:
    return AESGCM(key).decrypt(blob[:12], blob[12:], aad)
