"""Email and password accounts for the web page.

One JSON file per account in AGENT_USERS_DIR, named by the SHA-256 of the
email, so two sign-ups never write the same file. On Cloud Run that folder
is the bucket folder gs://<bucket>/agent/users/ mounted at /users, so
accounts survive restarts. Each file is written to a temporary name and
renamed into place, and a new account is created with O_EXCL, so a second
sign-up with the same email fails instead of overwriting the first.

Passwords are hashed with scrypt (hashlib) and a random 16-byte salt per
account. A session is a signed cookie (HMAC-SHA256 with AGENT_SESSION_SECRET)
holding the email, an expiry and a short fingerprint of the account's
salt: a password reset changes the salt, which signs out every old session.

There is no email sending. A forgotten password is reset by the team:

    python -m agent.users reset someone@example.org      # prints a new
                                                         # temporary password
    python -m agent.users list
    python -m agent.users delete someone@example.org

Set AGENT_USERS_DIR first (a local folder, or gs://BUCKET/agent/users to
work on the deployed accounts through gcsfs).
"""

import argparse
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agent import config

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")
MIN_PASSWORD, MAX_PASSWORD = 8, 128
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
SESSION_DAYS = 7
COOKIE = "ts_session"


class AuthError(ValueError):
    """A sign-up or sign-in that cannot go ahead; the message is shown on
    the page."""


def users_dir():
    """Where the account files live."""
    return os.environ.get("AGENT_USERS_DIR",
                          str(config.AGENT_ROOT / ".users"))


def clean_email(raw):
    """The email in lower case, or AuthError if it does not look like one."""
    email = (raw or "").strip().lower()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    return email


def check_password(password):
    """AuthError if the password is too short or too long."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        raise AuthError(f"Use at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AuthError(f"Use at most {MAX_PASSWORD} characters.")


def hash_password(password, salt=None):
    """(salt hex, hash hex) of a password with scrypt."""
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32,
                            maxmem=64 * 1024 * 1024, **SCRYPT)
    return salt.hex(), digest.hex()


def verify_password(password, record):
    """True if the password matches the account record."""
    try:
        _, digest = hash_password(password, bytes.fromhex(record["salt"]))
    except (KeyError, ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, record.get("hash", ""))


# ---------------------------------------------------------------------------
# Storage: a local (or mounted) folder, or gs:// through gcsfs for the CLI
# ---------------------------------------------------------------------------

class Store:
    """The account files in one folder."""

    def __init__(self, folder=None):
        self.folder = str(folder or users_dir())
        self.remote = self.folder.startswith("gs://")
        self._lock = threading.Lock()
        if self.remote:
            import gcsfs
            self.fs = gcsfs.GCSFileSystem()
            self.root = self.folder.removeprefix("gs://").rstrip("/")

    @staticmethod
    def key(email):
        """File name of an account."""
        return hashlib.sha256(email.encode()).hexdigest() + ".json"

    def get(self, email):
        """The account record, or None."""
        name = self.key(email)
        try:
            if self.remote:
                path = f"{self.root}/{name}"
                if not self.fs.exists(path):
                    return None
                return json.loads(self.fs.cat(path))
            path = Path(self.folder) / name
            return json.loads(path.read_text()) if path.exists() else None
        except (OSError, ValueError) as exc:
            logger.warning("unreadable account file %s: %s", name, exc)
            return None

    def put(self, record, new=False):
        """Write an account. With new=True, fail (AuthError) if the account
        already exists."""
        name = self.key(record["email"])
        body = json.dumps(record, indent=1)
        with self._lock:
            if self.remote:
                path = f"{self.root}/{name}"
                if new and self.fs.exists(path):
                    raise AuthError("An account with this email exists.")
                self.fs.pipe(path, body.encode())
                return
            Path(self.folder).mkdir(parents=True, exist_ok=True)
            final = Path(self.folder) / name
            if new:
                try:
                    fd = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                 0o600)
                except FileExistsError:
                    raise AuthError("An account with this email exists.")
                with os.fdopen(fd, "w") as f:
                    f.write(body)
                return
            tmp = final.with_name(f".{name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(body)
            os.replace(tmp, final)

    def delete(self, email):
        """Remove an account; True if there was one."""
        name = self.key(email)
        if self.remote:
            path = f"{self.root}/{name}"
            if self.fs.exists(path):
                self.fs.rm(path)
                return True
            return False
        path = Path(self.folder) / name
        if path.exists():
            path.unlink()
            return True
        return False

    def emails(self):
        """Every account's email."""
        out = []
        if self.remote:
            for path in self.fs.glob(f"{self.root}/*.json"):
                try:
                    out.append(json.loads(self.fs.cat(path))["email"])
                except (OSError, ValueError, KeyError):
                    pass
        elif Path(self.folder).exists():
            for path in Path(self.folder).glob("*.json"):
                try:
                    out.append(json.loads(path.read_text())["email"])
                except (OSError, ValueError, KeyError):
                    pass
        return sorted(out)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_user(store, email, password):
    """A new account; AuthError if the input is not valid or the email is
    taken."""
    email = clean_email(email)
    check_password(password)
    if store.get(email) is not None:
        raise AuthError("An account with this email exists. Sign in "
                        "instead.")
    salt, digest = hash_password(password)
    record = {"email": email, "salt": salt, "hash": digest,
              "algo": "scrypt", **SCRYPT, "created": _now()}
    store.put(record, new=True)
    return record


def authenticate(store, email, password):
    """The account record if email and password match, else None. A wrong
    email takes as long as a wrong password."""
    try:
        email = clean_email(email)
    except AuthError:
        return None
    record = store.get(email)
    if record is None:
        hash_password(password or "", b"0" * 16)  # same cost as a real check
        return None
    return record if verify_password(password or "", record) else None


def reset_password(store, email, password=None):
    """Give an account a new password (a random one if none is given) and a
    new salt, which signs out its sessions. Returns the password."""
    email = clean_email(email)
    record = store.get(email)
    if record is None:
        raise AuthError(f"No account for {email}.")
    password = password or secrets.token_urlsafe(9)
    check_password(password)
    record["salt"], record["hash"] = hash_password(password)
    record["reset"] = _now()
    store.put(record)
    return password


def use_quota(store, email, name, limit, today=None):
    """Count one use of a limited feature (`name`, e.g. "pdf") for today on
    the account record; returns the uses left, or AuthError when the day's
    limit is reached. Kept on the account so it holds across restarts and
    instances."""
    today = today or datetime.now(timezone.utc).date().isoformat()
    record = store.get(email)
    if record is None:
        raise AuthError("No such account.")
    quota = record.setdefault("quota", {})
    day, used = quota.get(name, [today, 0])
    used = used if day == today else 0
    if used >= limit:
        raise AuthError(f"The daily limit of {limit} is reached. Try again "
                        "tomorrow.")
    quota[name] = [today, used + 1]
    store.put(record)
    return limit - used - 1


# ---------------------------------------------------------------------------
# Session cookie
# ---------------------------------------------------------------------------

_DEV_KEY = None


def session_key():
    """The signing key: AGENT_SESSION_SECRET, or (local runs only) a random
    key per process, so sessions end when the process restarts."""
    global _DEV_KEY
    key = os.environ.get("AGENT_SESSION_SECRET")
    if key:
        return key.encode()
    if _DEV_KEY is None:
        logger.warning("AGENT_SESSION_SECRET is not set: using a random key "
                       "for this process (local runs only)")
        _DEV_KEY = secrets.token_bytes(32)
    return _DEV_KEY


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(body):
    return _b64(hmac.new(session_key(), body.encode(), hashlib.sha256)
                .digest())


def fingerprint(record):
    """Short value that changes when the password is reset."""
    return hashlib.sha256(record["salt"].encode()).hexdigest()[:12]


def make_session(record, days=SESSION_DAYS):
    """The cookie value for a signed-in account."""
    payload = {"e": record["email"], "v": fingerprint(record),
               "x": int(time.time()) + days * 86400}
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    return f"{body}.{_sign(body)}"


def read_session(store, value):
    """The account record of a valid, unexpired cookie, else None."""
    if not value or value.count(".") != 1:
        return None
    body, sig = value.split(".")
    if not hmac.compare_digest(sig, _sign(body)):
        return None
    try:
        payload = json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or payload.get("x", 0) < time.time():
        return None
    record = store.get(str(payload.get("e", "")))
    if record is None or payload.get("v") != fingerprint(record):
        return None
    return record


# ---------------------------------------------------------------------------
# Rate limiting (per process; Cloud Run runs at most two instances)
# ---------------------------------------------------------------------------

class RateLimit:
    """At most `limit` events per key within `window` seconds."""

    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.hits = {}
        self._lock = threading.Lock()

    def blocked(self, key):
        """Seconds to wait if the key is over its limit, else 0."""
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self.hits.get(key, []) if now - t < self.window]
            self.hits[key] = hits
            if len(hits) >= self.limit:
                return int(self.window - (now - hits[0])) + 1
            return 0

    def add(self, key):
        with self._lock:
            self.hits.setdefault(key, []).append(time.monotonic())
            if len(self.hits) > 10000:  # forget old keys
                now = time.monotonic()
                self.hits = {k: v for k, v in self.hits.items()
                             if v and now - v[-1] < self.window}

    def clear(self, key):
        with self._lock:
            self.hits.pop(key, None)


def main():
    """The admin command line: reset, list, delete."""
    p = argparse.ArgumentParser(prog="python -m agent.users",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", help="account folder (default AGENT_USERS_DIR)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reset", help="give an account a new password")
    r.add_argument("email")
    r.add_argument("--password", help="the new password (default: random)")
    sub.add_parser("list", help="list the accounts")
    d = sub.add_parser("delete", help="delete an account")
    d.add_argument("email")
    a = p.parse_args()
    store = Store(a.dir)
    try:
        if a.cmd == "reset":
            pw = reset_password(store, a.email, a.password)
            print(f"New password for {clean_email(a.email)}: {pw}")
            print("Old sessions are signed out. Send the password to the "
                  "person directly and ask them to keep it private.")
        elif a.cmd == "list":
            for e in store.emails():
                print(e)
        elif a.cmd == "delete":
            print("deleted" if store.delete(clean_email(a.email))
                  else "no such account")
    except AuthError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
