"""Create a sign-in account, or reset a forgotten password, from the command line (passwords are prompted, never echoed).

    python scripts/create_user.py                       # create a user interactively
    python scripts/create_user.py --initial             # create the account from IR_ADMIN_USERNAME / IR_ADMIN_PASSWORD
    python scripts/create_user.py --reset USERNAME      # set a new password for an existing user (local recovery)
"""
from __future__ import annotations

import argparse
import getpass
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intellirecourse import auth  # noqa: E402


def _ask_password(username: str) -> str:
    while True:
        pw = getpass.getpass("New password: ")
        err = auth.validate_new_password(pw, username)
        if err:
            print(err)
            continue
        if getpass.getpass("Confirm password: ") != pw:
            print("Passwords do not match.")
            continue
        return pw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--initial", action="store_true", help="create the IR_ADMIN_USERNAME account if missing")
    ap.add_argument("--reset", metavar="USERNAME", help="set a new password for an existing user")
    args = ap.parse_args()
    auth.init_db()
    if args.initial:
        state = auth.ensure_initial_admin()
        print({"created": "Initial account created.", "exists": "Initial account already exists; left unchanged.",
               "not_configured": "IR_ADMIN_USERNAME / IR_ADMIN_PASSWORD not set; no account created."}[state])
        return 0
    if args.reset:
        user = auth.get_user(args.reset)
        if not user:
            print("No such user.")
            return 1
        pw = _ask_password(user.username)
        with closing(auth._conn()) as c, c:
            c.execute("UPDATE users SET password_hash = ?, password_changed_at = ? WHERE id = ?",
                      (auth.hash_password(pw), auth._now_text(), user.id))
            c.execute("UPDATE auth_sessions SET revoked = 1 WHERE user_id = ?", (user.id,))
            c.execute("DELETE FROM login_attempts WHERE username = ?", (auth._key(user.username),))
        print(f"Password for {user.username} updated; existing sessions signed out.")
        return 0
    username = input("Username: ").strip()
    err = auth.validate_username(username)
    if err:
        print(err)
        return 1
    try:
        auth.create_user(username, _ask_password(username))
    except ValueError as e:
        print(e)
        return 1
    print(f"User {username} created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
