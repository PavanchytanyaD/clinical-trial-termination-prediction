"""Sign-up, sign-in and sign-out routes of the web page (agent/users.py
holds the accounts and the session cookie).

    POST /api/auth/signup    {"email", "password"} -> account + session
    POST /api/auth/signin    {"email", "password"} -> session
    POST /api/auth/signout   ends the session
    POST /api/auth/password  {"current", "new"} (signed in)
    GET  /api/auth/me        {"signed_in": bool, "email": ...}

Sign-in is rate limited per client address and per email, sign-up per
client address. Signing in unlocks scoring any trial of the data version;
writing a new report with Claude still needs the access code.
"""

import hmac
import os

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from agent import users

# Failed sign-ins per address and per email in 15 minutes, sign-ups per
# address in an hour.
SIGNIN_PER_IP = users.RateLimit(10, 15 * 60)
SIGNIN_PER_EMAIL = users.RateLimit(5, 15 * 60)
SIGNUP_PER_IP = users.RateLimit(5, 60 * 60)

router = APIRouter()


class Credentials(BaseModel):
    """Email and password, as typed on the page."""
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=users.MAX_PASSWORD)


class PasswordChange(BaseModel):
    """The current password and a new one."""
    current: str = Field(..., max_length=users.MAX_PASSWORD)
    new: str = Field(..., max_length=users.MAX_PASSWORD)


def client_ip(request):
    """The caller's address. Cloud Run appends the real client address to
    X-Forwarded-For, so the last entry is the one a client cannot fake."""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def store(request):
    """The account store of this app."""
    return request.app.state.users


def current_user(request):
    """The signed-in account, or None."""
    return users.read_session(store(request),
                              request.cookies.get(users.COOKIE))


def require_user(request: Request):
    """FastAPI dependency: the signed-in account, or 401."""
    record = current_user(request)
    if record is None:
        raise HTTPException(401, "sign in to use this")
    return record


def has_code(request):
    """True if the request carries the team's access code (X-Access-Code
    equal to AGENT_PASSCODE). Without a configured code nothing matches."""
    code = os.environ.get("AGENT_PASSCODE") or ""
    sent = request.headers.get("x-access-code") or ""
    return bool(code) and hmac.compare_digest(sent.encode(), code.encode())


def require_user_or_code(request: Request):
    """FastAPI dependency for the machine endpoints (/api/score,
    /api/trials, /predict, /api/meta): a signed-in account, or the access
    code (deploy checks and scripts); else 401."""
    record = current_user(request)
    if record is not None:
        return record
    if has_code(request):
        return {"email": None, "machine": True}
    raise HTTPException(401, "sign in, or send the access code in "
                             "X-Access-Code")


def _set_session(response, record):
    secure = os.environ.get("AGENT_COOKIE_SECURE", "1") != "0"
    response.set_cookie(users.COOKIE, users.make_session(record),
                        max_age=users.SESSION_DAYS * 86400, path="/",
                        httponly=True, secure=secure, samesite="lax")


def _too_many(seconds):
    raise HTTPException(429, "Too many attempts. Try again in "
                             f"{max(1, round(seconds / 60))} minutes.",
                        headers={"Retry-After": str(seconds)})


@router.post("/api/auth/signup", status_code=201)
def signup(body: Credentials, request: Request, response: Response):
    """Create an account and sign it in."""
    ip = client_ip(request)
    wait = SIGNUP_PER_IP.blocked(ip)
    if wait:
        _too_many(wait)
    try:
        record = users.create_user(store(request), body.email, body.password)
    except users.AuthError as exc:
        raise HTTPException(422, str(exc))
    SIGNUP_PER_IP.add(ip)
    _set_session(response, record)
    return {"signed_in": True, "email": record["email"]}


@router.post("/api/auth/signin")
def signin(body: Credentials, request: Request, response: Response):
    """Check the password and start a session."""
    ip = client_ip(request)
    email = (body.email or "").strip().lower()
    wait = SIGNIN_PER_IP.blocked(ip) or SIGNIN_PER_EMAIL.blocked(email)
    if wait:
        _too_many(wait)
    record = users.authenticate(store(request), body.email, body.password)
    if record is None:
        SIGNIN_PER_IP.add(ip)
        SIGNIN_PER_EMAIL.add(email)
        raise HTTPException(401, "That email and password do not match.")
    SIGNIN_PER_EMAIL.clear(email)
    _set_session(response, record)
    return {"signed_in": True, "email": record["email"]}


@router.post("/api/auth/signout")
def signout(response: Response):
    """End the session (the cookie is removed)."""
    secure = os.environ.get("AGENT_COOKIE_SECURE", "1") != "0"
    response.delete_cookie(users.COOKIE, path="/", httponly=True,
                           secure=secure, samesite="lax")
    return {"signed_in": False}


@router.post("/api/auth/password")
def change_password(body: PasswordChange, request: Request,
                    response: Response):
    """Change the password of the signed-in account; other sessions end."""
    record = require_user(request)
    ip = client_ip(request)
    wait = SIGNIN_PER_IP.blocked(ip)
    if wait:
        _too_many(wait)
    if not users.verify_password(body.current, record):
        SIGNIN_PER_IP.add(ip)
        raise HTTPException(401, "The current password is not right.")
    try:
        users.reset_password(store(request), record["email"], body.new)
    except users.AuthError as exc:
        raise HTTPException(422, str(exc))
    _set_session(response, store(request).get(record["email"]))
    return {"signed_in": True, "email": record["email"]}


@router.get("/api/auth/me")
def me(request: Request, response: Response):
    """Whether the visitor is signed in, and as whom."""
    response.headers["Cache-Control"] = "no-store"
    record = current_user(request)
    if record is None:
        return {"signed_in": False}
    return {"signed_in": True, "email": record["email"]}
