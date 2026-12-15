"""Authentication: account bootstrap, hashing, login, lockout, sessions, logout, password change, app gate."""
import sqlite3
import time
from pathlib import Path

import pytest

from intellirecourse import auth, config

ADMIN, PW = "intelli_admin", "IR@Local2026!"
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def dbp(tmp_path, monkeypatch):
    p = tmp_path / "auth.db"
    monkeypatch.setattr(config, "DB_PATH", p)
    monkeypatch.setenv("IR_ADMIN_USERNAME", ADMIN)
    monkeypatch.setenv("IR_ADMIN_PASSWORD", PW)
    return p


def test_initial_admin_created_once_and_never_reset(dbp, monkeypatch):
    assert auth.ensure_initial_admin(dbp) == "created"
    h1 = sqlite3.connect(dbp).execute("SELECT password_hash FROM users").fetchone()[0]
    monkeypatch.setenv("IR_ADMIN_PASSWORD", "Different#Pass99")
    assert auth.ensure_initial_admin(dbp) == "exists"
    h2 = sqlite3.connect(dbp).execute("SELECT password_hash FROM users").fetchone()[0]
    assert h1 == h2 and auth.count_users(dbp) == 1
    assert auth.authenticate(ADMIN, PW, dbp).ok


def test_not_configured_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("IR_ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("IR_ADMIN_PASSWORD", raising=False)
    assert auth.ensure_initial_admin(tmp_path / "x.db") == "not_configured"
    assert auth.count_users(tmp_path / "x.db") == 0


def test_password_is_hashed_with_bcrypt(dbp):
    auth.ensure_initial_admin(dbp)
    row = sqlite3.connect(dbp).execute("SELECT id, username, password_hash, created_at, status FROM users").fetchone()
    assert row[2].startswith("$2b$12$") and len(row[2]) == 60 and PW not in row[2]
    assert len(row[0]) == 36 and row[3] and row[4] == "active"
    assert PW.encode() not in dbp.read_bytes()


def test_login_correct_and_wrong(dbp):
    auth.ensure_initial_admin(dbp)
    ok = auth.authenticate(ADMIN, PW, dbp)
    assert ok.ok and ok.token and ok.user.username == ADMIN
    assert auth.get_user(ADMIN, dbp).last_login_at is not None
    for u, p in [(ADMIN, "wrong-password"), ("nobody", PW), (ADMIN, PW.lower()), (ADMIN, PW + " ")]:
        r = auth.authenticate(u, p, dbp)
        assert not r.ok and r.token is None and r.error == auth.GENERIC_ERROR  # same message for unknown users


def test_empty_and_invalid_input(dbp):
    auth.ensure_initial_admin(dbp)
    for u, p in [("", ""), (ADMIN, ""), ("", PW), ("   ", PW)]:
        r = auth.authenticate(u, p, dbp)
        assert not r.ok and r.error == "Enter your username and password."
    assert not auth.authenticate("x' OR '1'='1", PW, dbp).ok  # rejected by validation, parameterised SQL anyway
    assert not auth.authenticate(ADMIN, "a" * 300, dbp).ok
    assert auth.validate_username("ab") and auth.validate_username("bad name") and not auth.validate_username(ADMIN)


def test_lockout_after_repeated_failures(dbp, monkeypatch):
    auth.ensure_initial_admin(dbp)
    for _ in range(auth.MAX_FAILED):
        assert auth.authenticate(ADMIN, "wrong-password", dbp).error == auth.GENERIC_ERROR
    locked = auth.authenticate(ADMIN, PW, dbp)  # even the right password is refused while locked
    assert not locked.ok and locked.locked_seconds > 0 and "Too many failed attempts" in locked.error
    # unknown usernames lock the same way (no username enumeration)
    for _ in range(auth.MAX_FAILED):
        auth.authenticate("ghost_user", "x", dbp)
    assert auth.authenticate("ghost_user", "x", dbp).locked_seconds > 0
    # after the lockout window, the account works again
    assert auth.lockout_remaining(ADMIN, dbp, now=time.time() + auth.LOCKOUT + 1) == 0
    monkeypatch.setattr(auth, "LOCKOUT", 0)
    assert auth.authenticate(ADMIN, PW, dbp).ok


def test_session_persistence_expiry_and_logout(dbp):
    auth.ensure_initial_admin(dbp)
    token = auth.authenticate(ADMIN, PW, dbp).token
    assert auth.validate_session(token, dbp).username == ADMIN
    assert auth.validate_session(token, dbp, now=time.time() + 60).username == ADMIN  # still valid on later reruns
    assert auth.validate_session(token, dbp, now=time.time() + auth.SESSION_IDLE + 120) is None  # idle expiry
    assert auth.validate_session(token, dbp) is None  # expired sessions stay revoked
    t2 = auth.authenticate(ADMIN, PW, dbp).token
    assert auth.validate_session(t2, dbp, now=time.time() + auth.SESSION_MAX + 1) is None  # absolute expiry
    t3 = auth.authenticate(ADMIN, PW, dbp).token
    auth.logout(t3, dbp)
    assert auth.validate_session(t3, dbp) is None
    assert auth.validate_session(None, dbp) is None and auth.validate_session("forged-token", dbp) is None
    stored = [r[0] for r in sqlite3.connect(dbp).execute("SELECT token_hash FROM auth_sessions")]
    assert t3 not in stored and all(len(h) == 64 for h in stored)  # only token hashes are stored


def test_change_password(dbp):
    auth.ensure_initial_admin(dbp)
    a = auth.authenticate(ADMIN, PW, dbp)
    other = auth.authenticate(ADMIN, PW, dbp).token
    new = "N3w-Secure#Pass"
    assert auth.change_password(a.user.id, "wrong", new, new, a.token, dbp) == "The current password is incorrect."
    assert auth.change_password(a.user.id, PW, new, new + "x", a.token, dbp) == "The new passwords do not match."
    assert auth.change_password(a.user.id, PW, "short", "short", a.token, dbp)
    assert auth.change_password(a.user.id, PW, "intelli_admin#X1", "intelli_admin#X1", a.token, dbp)  # contains username
    assert auth.change_password(a.user.id, PW, PW, PW, a.token, dbp)  # same as current
    assert auth.change_password(a.user.id, PW, new, new, a.token, dbp) is None
    assert auth.validate_session(a.token, dbp) is not None  # current session kept
    assert auth.validate_session(other, dbp) is None  # other sessions signed out
    assert not auth.authenticate(ADMIN, PW, dbp).ok and auth.authenticate(ADMIN, new, dbp).ok


def test_account_survives_restart(dbp):
    auth.ensure_initial_admin(dbp)
    auth.change_password(auth.get_user(ADMIN, dbp).id, PW, "After#Restart42", "After#Restart42", None, dbp)
    import importlib
    importlib.reload(auth)  # simulate a fresh process: module state rebuilt, database file kept
    assert auth.ensure_initial_admin(dbp) == "exists"
    assert auth.authenticate(ADMIN, "After#Restart42", dbp).ok


# ---------------------------------------------------------------- Streamlit app gate
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=120)


def _texts(at):
    return " ".join([m.value for m in at.markdown] + [t.value for t in at.title] + [e.value for e in at.error]
                    + [w.value for w in at.warning] + [i.value for i in at.info])


def _login(at, user, pw):
    at.text_input[0].input(user)
    at.text_input[1].input(pw)
    next(b for b in at.button if b.label == "Sign in").click().run()


def test_app_requires_login_and_logs_in_and_out(dbp):
    at = _app()
    at.run()
    assert "Welcome back" in _texts(at)
    assert "Welcome to IntelliRecourse" not in _texts(at) and not at.sidebar.button  # no dashboard or navigation
    at.session_state["page"] = "Reports & History"  # trying to reach an internal page without a session
    at.run()
    assert "Welcome back" in _texts(at) and not at.sidebar.button

    _login(at, ADMIN, "wrong-password")
    assert auth.GENERIC_ERROR in _texts(at) and "Welcome back" in _texts(at)
    _login(at, "", "")
    assert "Enter your username and password." in _texts(at)

    _login(at, ADMIN, PW)
    assert not at.exception
    assert "Welcome to IntelliRecourse" in _texts(at)
    assert any(b.label == "Log out" for b in at.sidebar.button)
    assert "auth_token" in at.session_state
    assert all(PW not in str(at.session_state[k]) for k in ("auth_token", "page", "service"))
    user_keys = [k for k in ("auth_token", "page", "service", "model_version") if k in at.session_state]
    assert not any("password" in k.lower() for k in user_keys)

    at.session_state["page"] = "Account"
    at.run()
    assert ADMIN in _texts(at) and not at.exception

    next(b for b in at.sidebar.button if b.label == "Log out").click().run()
    assert "Welcome back" in _texts(at) and "auth_token" not in at.session_state


def test_app_expired_session_returns_to_login(dbp, monkeypatch):
    at = _app()
    at.run()
    _login(at, ADMIN, PW)
    assert "Welcome to IntelliRecourse" in _texts(at)
    monkeypatch.setattr(auth, "SESSION_IDLE", -1)
    at.run()
    assert "Your session has expired" in _texts(at) and "Welcome to IntelliRecourse" not in _texts(at)


def test_app_change_password_form(dbp):
    at = _app()
    at.run()
    _login(at, ADMIN, PW)
    at.session_state["page"] = "Account"
    at.run()
    fields = {t.label: t for t in at.text_input}
    fields["Current password"].input("not-my-password")
    fields["New password"].input("Fresh#Passw0rd")
    fields["Confirm new password"].input("Fresh#Passw0rd")
    next(b for b in at.button if b.label == "Update password").click().run()
    assert "The current password is incorrect." in _texts(at)
    fields = {t.label: t for t in at.text_input}
    fields["Current password"].input(PW)
    fields["New password"].input("Fresh#Passw0rd")
    fields["Confirm new password"].input("Fresh#Passw0rd")
    next(b for b in at.button if b.label == "Update password").click().run()
    assert not at.exception and any("Password updated" in s.value for s in at.success)
    assert auth.authenticate(ADMIN, "Fresh#Passw0rd").ok and not auth.authenticate(ADMIN, PW).ok
