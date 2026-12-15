"""Username + password authentication for IntelliRecourse (local SQLite, bcrypt).

Design
- Passwords are hashed with bcrypt (cost 12). Plaintext passwords are never stored, logged or kept in session state.
- Sessions are server-side: a random token lives only in the Streamlit session (server memory); the database keeps
  its SHA-256 hash with idle and absolute expiry, so logout and password changes revoke sessions server-side.
- Failed logins are rate limited per username: after MAX_FAILED failures inside FAIL_WINDOW the username is locked
  for LOCKOUT. Lockout applies equally to unknown usernames, and unknown users still cost one bcrypt check, so
  responses do not reveal which usernames exist.
- The initial account is created from IR_ADMIN_USERNAME / IR_ADMIN_PASSWORD (environment or .env) only when that
  username does not exist yet; an existing account is never reset.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import bcrypt

from . import config

BCRYPT_ROUNDS = 12
MAX_FAILED = int(os.getenv("IR_LOGIN_MAX_FAILED", "5"))
FAIL_WINDOW = int(os.getenv("IR_LOGIN_WINDOW_MINUTES", "15")) * 60
LOCKOUT = int(os.getenv("IR_LOGIN_LOCKOUT_MINUTES", "15")) * 60
SESSION_IDLE = int(os.getenv("IR_SESSION_IDLE_MINUTES", "30")) * 60
SESSION_MAX = int(os.getenv("IR_SESSION_MAX_HOURS", "8")) * 3600

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MAX_PASSWORD_BYTES = 72  # bcrypt only uses the first 72 bytes; longer passwords are rejected, not truncated
MIN_PASSWORD_LEN = 10

AUTH_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login_at TEXT,
    password_changed_at TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled'))
);
CREATE TABLE IF NOT EXISTS login_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    attempted_at REAL NOT NULL,
    success INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_attempts_user ON login_attempts (username, attempted_at);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    created_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    expires_at REAL NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
"""

GENERIC_ERROR = "Incorrect username or password."
# Hash of a random throwaway value: unknown usernames are checked against it so they take as long as real ones.
_DUMMY_HASH = bcrypt.hashpw(secrets.token_bytes(16), bcrypt.gensalt(BCRYPT_ROUNDS))


@dataclass
class User:
    id: str
    username: str
    created_at: str
    last_login_at: str | None
    status: str


@dataclass
class LoginResult:
    ok: bool
    user: User | None = None
    token: str | None = None
    error: str | None = None
    locked_seconds: int = 0


def _now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _conn(path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(path or config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(db_path))
    c.executescript(AUTH_SQL)
    return c


def _row_user(row) -> User:
    return User(id=row[0], username=row[1], created_at=row[2], last_login_at=row[3], status=row[4])


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------- validation
def validate_username(username: str) -> str | None:
    if not username:
        return "Enter a username."
    if not USERNAME_RE.match(username):
        return "Usernames are 3-32 characters: letters, digits, '.', '_' or '-'."
    return None


def validate_new_password(password: str, username: str = "") -> str | None:
    """Return an error message, or None if the password meets the policy."""
    if len(password) < MIN_PASSWORD_LEN:
        return f"Use at least {MIN_PASSWORD_LEN} characters."
    if len(password.encode()) > MAX_PASSWORD_BYTES:
        return f"Use at most {MAX_PASSWORD_BYTES} bytes."
    classes = sum(bool(re.search(p, password)) for p in (r"[a-z]", r"[A-Z]", r"\d", r"[^A-Za-z0-9]"))
    if classes < 3:
        return "Use at least three of: lowercase, uppercase, digits, symbols."
    if username and username.lower() in password.lower():
        return "The password must not contain the username."
    return None


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(BCRYPT_ROUNDS)).decode()


def verify_password(password: str, password_hash: str) -> bool:
    pw = password.encode()
    if len(pw) > MAX_PASSWORD_BYTES:
        bcrypt.checkpw(b"x", _DUMMY_HASH)
        return False
    try:
        return bcrypt.checkpw(pw, password_hash.encode())
    except ValueError:
        return False


# ---------------------------------------------------------------- users
def init_db(path: Path | None = None) -> None:
    with closing(_conn(path)):
        pass


def get_user(username: str, path: Path | None = None) -> User | None:
    with closing(_conn(path)) as c:
        row = c.execute("SELECT id, username, created_at, last_login_at, status FROM users WHERE username = ?",
                        (username.strip(),)).fetchone()
    return _row_user(row) if row else None


def count_users(path: Path | None = None) -> int:
    with closing(_conn(path)) as c:
        return int(c.execute("SELECT COUNT(*) FROM users").fetchone()[0])


def create_user(username: str, password: str, path: Path | None = None) -> User:
    username = username.strip()
    err = validate_username(username) or validate_new_password(password, username)
    if err:
        raise ValueError(err)
    uid, now = str(uuid.uuid4()), _now_text()
    with closing(_conn(path)) as c, c:
        try:
            c.execute("INSERT INTO users (id, username, password_hash, created_at, password_changed_at, status)"
                      " VALUES (?,?,?,?,?, 'active')", (uid, username, hash_password(password), now, now))
        except sqlite3.IntegrityError:
            raise ValueError("That username already exists.") from None
    return User(uid, username, now, None, "active")


def ensure_initial_admin(path: Path | None = None) -> str:
    """Create the initial account from IR_ADMIN_USERNAME / IR_ADMIN_PASSWORD if it does not exist.

    Returns "created", "exists" or "not_configured". Never changes an existing account.
    """
    username = os.getenv("IR_ADMIN_USERNAME", "").strip()
    password = os.getenv("IR_ADMIN_PASSWORD", "")
    if not username or not password:
        return "not_configured"
    if get_user(username, path):
        return "exists"
    try:
        create_user(username, password, path)
    except ValueError as e:
        if "already exists" in str(e):  # created concurrently by another session
            return "exists"
        raise
    return "created"


# ---------------------------------------------------------------- rate limiting
def _key(username: str) -> str:
    return username.strip().lower()[:64]


def lockout_remaining(username: str, path: Path | None = None, now: float | None = None) -> int:
    """Seconds until this username may try again (0 = not locked)."""
    now = time.time() if now is None else now
    with closing(_conn(path)) as c:
        last_ok = c.execute("SELECT MAX(attempted_at) FROM login_attempts WHERE username = ? AND success = 1",
                            (_key(username),)).fetchone()[0] or 0
        rows = c.execute("SELECT attempted_at FROM login_attempts WHERE username = ? AND success = 0 AND attempted_at > ?"
                         " ORDER BY attempted_at DESC", (_key(username), max(last_ok, now - FAIL_WINDOW - LOCKOUT))).fetchall()
    fails = [r[0] for r in rows]
    # locked if MAX_FAILED failures fall within FAIL_WINDOW; the lock lasts LOCKOUT after the latest of them
    for i in range(len(fails) - MAX_FAILED + 1):
        if fails[i] - fails[i + MAX_FAILED - 1] <= FAIL_WINDOW:
            return max(0, int(fails[i] + LOCKOUT - now))
    return 0


def _record_attempt(c: sqlite3.Connection, username: str, success: bool) -> None:
    now = time.time()
    c.execute("INSERT INTO login_attempts (username, attempted_at, success) VALUES (?,?,?)", (_key(username), now, int(success)))
    c.execute("DELETE FROM login_attempts WHERE attempted_at < ?", (now - 7 * 86400,))


# ---------------------------------------------------------------- login / sessions
def authenticate(username: str, password: str, path: Path | None = None) -> LoginResult:
    username = (username or "").strip()
    password = password or ""
    if not username or not password:
        return LoginResult(False, error="Enter your username and password.")
    if len(username) > 64 or len(password) > 256:
        return LoginResult(False, error=GENERIC_ERROR)
    wait = lockout_remaining(username, path)
    if wait:
        return LoginResult(False, error=f"Too many failed attempts. Try again in {max(1, -(-wait // 60))} minute(s).",
                           locked_seconds=wait)
    with closing(_conn(path)) as c, c:
        row = c.execute("SELECT id, username, created_at, last_login_at, status, password_hash FROM users WHERE username = ?",
                        (username,)).fetchone() if USERNAME_RE.match(username) else None
        if row is None:
            bcrypt.checkpw(b"invalid", _DUMMY_HASH)  # equalise timing for unknown usernames
            ok = False
        else:
            ok = verify_password(password, row[5]) and row[4] == "active"
        _record_attempt(c, username, ok)
        if not ok:
            return LoginResult(False, error=GENERIC_ERROR)
        now_txt = _now_text()
        c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now_txt, row[0]))
        token = secrets.token_urlsafe(32)
        now = time.time()
        c.execute("INSERT INTO auth_sessions (token_hash, user_id, created_at, last_seen, expires_at) VALUES (?,?,?,?,?)",
                  (_hash_token(token), row[0], now, now, now + SESSION_MAX))
        c.execute("DELETE FROM auth_sessions WHERE expires_at < ? OR revoked = 1", (now - 86400,))
    return LoginResult(True, user=User(row[0], row[1], row[2], now_txt, row[4]), token=token)


def validate_session(token: str | None, path: Path | None = None, now: float | None = None) -> User | None:
    """Return the signed-in user for a session token, or None if missing, revoked, idle too long or expired."""
    if not token:
        return None
    now = time.time() if now is None else now
    with closing(_conn(path)) as c, c:
        row = c.execute(
            "SELECT s.last_seen, s.expires_at, s.revoked, u.id, u.username, u.created_at, u.last_login_at, u.status"
            " FROM auth_sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?", (_hash_token(token),)).fetchone()
        if not row:
            return None
        last_seen, expires_at, revoked = row[0], row[1], row[2]
        if revoked or now > expires_at or now - last_seen > SESSION_IDLE or row[7] != "active":
            c.execute("UPDATE auth_sessions SET revoked = 1 WHERE token_hash = ?", (_hash_token(token),))
            return None
        c.execute("UPDATE auth_sessions SET last_seen = ? WHERE token_hash = ?", (now, _hash_token(token)))
    return _row_user(row[3:])


def logout(token: str | None, path: Path | None = None) -> None:
    if not token:
        return
    with closing(_conn(path)) as c, c:
        c.execute("UPDATE auth_sessions SET revoked = 1 WHERE token_hash = ?", (_hash_token(token),))


def change_password(user_id: str, current: str, new: str, confirm: str, keep_token: str | None = None,
                    path: Path | None = None) -> str | None:
    """Change a password after confirming the current one. Returns an error message, or None on success.

    All other sessions of the user are revoked; the session in keep_token stays signed in.
    """
    if not current or not new or not confirm:
        return "Fill in all three fields."
    if new != confirm:
        return "The new passwords do not match."
    with closing(_conn(path)) as c, c:
        row = c.execute("SELECT username, password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return "Account not found."
        if lockout_remaining(row[0], path):
            return "Too many failed attempts. Try again later."
        if not verify_password(current, row[1]):
            _record_attempt(c, row[0], False)  # wrong current passwords count toward the lockout
            return "The current password is incorrect."
        if current == new:
            return "Choose a password different from the current one."
        err = validate_new_password(new, row[0])
        if err:
            return err
        c.execute("UPDATE users SET password_hash = ?, password_changed_at = ? WHERE id = ?",
                  (hash_password(new), _now_text(), user_id))
        keep = _hash_token(keep_token) if keep_token else ""
        c.execute("UPDATE auth_sessions SET revoked = 1 WHERE user_id = ? AND token_hash != ?", (user_id, keep))
    return None
