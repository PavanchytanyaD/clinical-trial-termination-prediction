"""Accounts (agent/users.py), the auth routes (agent/accounts.py), and the
signed-in endpoints /api/browse and /api/live."""

import json

import pytest
from fastapi.testclient import TestClient

from agent import accounts, users
from agent.graph import Resources
from agent.service import create_app

from conftest import QUERY, StubScorer

PW = "test-pass-123"


class StubExplainer:
    def __init__(self, index):
        self.resources = Resources(index=index, scorer=StubScorer(),
                                   use_llm=True)


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    """Each test: its own account folder, a known signing key, and empty
    rate limits."""
    monkeypatch.setenv("AGENT_USERS_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("AGENT_SESSION_SECRET", "test-only-key")
    monkeypatch.delenv("AGENT_PASSCODE", raising=False)
    for rl in (accounts.SIGNIN_PER_IP, accounts.SIGNIN_PER_EMAIL,
               accounts.SIGNUP_PER_IP):
        rl.hits.clear()


def client(index):
    # https, so the Secure cookie is sent back like in a browser
    return TestClient(create_app(lambda: StubExplainer(index)),
                      base_url="https://testserver")


def signup(c, email="ana@example.test", password=PW):
    return c.post("/api/auth/signup", json={"email": email,
                                            "password": password})


# ---------- hashing and the store ----------

def test_password_hash_is_salted_and_verifies():
    s1, h1 = users.hash_password(PW)
    s2, h2 = users.hash_password(PW)
    assert s1 != s2 and h1 != h2            # a new salt every time
    rec = {"salt": s1, "hash": h1}
    assert users.verify_password(PW, rec)
    assert not users.verify_password(PW + "x", rec)
    assert not users.verify_password(PW, {"salt": "zz", "hash": h1})


def test_store_never_keeps_the_password(tmp_path):
    store = users.Store(tmp_path)
    users.create_user(store, " Ana@Example.TEST ", PW)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    body = files[0].read_text()
    assert PW not in body
    rec = json.loads(body)
    assert rec["email"] == "ana@example.test" and rec["algo"] == "scrypt"
    assert users.authenticate(store, "ANA@example.test", PW)
    assert users.authenticate(store, "ana@example.test", "nope-nope") is None
    assert users.authenticate(store, "nobody@example.test", PW) is None


def test_duplicate_and_invalid_signups(tmp_path):
    store = users.Store(tmp_path)
    users.create_user(store, "ana@example.test", PW)
    with pytest.raises(users.AuthError):
        users.create_user(store, "ANA@example.test", PW)
    for email, pw in (("not-an-email", PW), ("a@b", PW),
                      ("ana2@example.test", "short"),
                      ("ana3@example.test", "x" * 129)):
        with pytest.raises(users.AuthError):
            users.create_user(store, email, pw)


def test_reset_changes_password_and_ends_sessions(tmp_path):
    store = users.Store(tmp_path)
    rec = users.create_user(store, "ana@example.test", PW)
    cookie = users.make_session(rec)
    assert users.read_session(store, cookie)["email"] == "ana@example.test"
    new = users.reset_password(store, "ana@example.test")
    assert len(new) >= users.MIN_PASSWORD
    assert users.read_session(store, cookie) is None      # signed out
    assert users.authenticate(store, "ana@example.test", PW) is None
    assert users.authenticate(store, "ana@example.test", new)


def test_cookie_is_signed_and_expires(tmp_path, monkeypatch):
    store = users.Store(tmp_path)
    rec = users.create_user(store, "ana@example.test", PW)
    cookie = users.make_session(rec)
    body, sig = cookie.split(".")
    other = users.create_user(store, "eve@example.test", PW)
    forged = users.make_session(other).split(".")[0] + "." + sig
    assert users.read_session(store, forged) is None
    assert users.read_session(store, body + ".x") is None
    assert users.read_session(store, "garbage") is None
    monkeypatch.setenv("AGENT_SESSION_SECRET", "another-key")
    assert users.read_session(store, cookie) is None
    monkeypatch.setenv("AGENT_SESSION_SECRET", "test-only-key")
    assert users.read_session(store, users.make_session(rec, days=-1)) is None


def test_admin_cli_reset(tmp_path, capsys):
    store = users.Store(tmp_path)
    users.create_user(store, "ana@example.test", PW)
    import sys
    argv = sys.argv
    try:
        sys.argv = ["agent.users", "--dir", str(tmp_path), "reset",
                    "ana@example.test", "--password", "brand-new-pass"]
        users.main()
        sys.argv = ["agent.users", "--dir", str(tmp_path), "list"]
        users.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "ana@example.test" in out
    assert users.authenticate(store, "ana@example.test", "brand-new-pass")


# ---------- the routes ----------

def test_signup_sets_a_safe_cookie(tiny_index):
    with client(tiny_index) as c:
        r = signup(c)
        assert r.status_code == 201
        cookie = r.headers["set-cookie"].lower()
        for flag in ("httponly", "secure", "samesite=lax", "path=/"):
            assert flag in cookie
        assert c.get("/api/auth/me").json() == {
            "signed_in": True, "email": "ana@example.test"}
        assert signup(c).status_code == 422          # email taken
        assert signup(c, "bad", PW).status_code == 422


def test_signin_signout(tiny_index):
    with client(tiny_index) as c:
        signup(c)
        c.post("/api/auth/signout")
        assert c.get("/api/auth/me").json() == {"signed_in": False}
        bad = c.post("/api/auth/signin", json={"email": "ana@example.test",
                                               "password": "wrong-pass"})
        assert bad.status_code == 401 and "set-cookie" not in bad.headers
        ok = c.post("/api/auth/signin", json={"email": "ANA@example.test",
                                              "password": PW})
        assert ok.status_code == 200
        assert c.get("/api/auth/me").json()["signed_in"] is True


def test_signin_is_rate_limited(tiny_index):
    with client(tiny_index) as c:
        signup(c)
        c.post("/api/auth/signout")
        codes = [c.post("/api/auth/signin",
                        json={"email": "ana@example.test",
                              "password": f"wrong-{i}-pass"}).status_code
                 for i in range(6)]
        assert codes[:5] == [401] * 5 and codes[5] == 429
        # even the right password waits now
        r = c.post("/api/auth/signin", json={"email": "ana@example.test",
                                             "password": PW})
        assert r.status_code == 429 and "retry-after" in r.headers


def test_change_password(tiny_index):
    with client(tiny_index) as c:
        signup(c)
        r = c.post("/api/auth/password", json={"current": "wrong-pass",
                                               "new": "new-pass-456"})
        assert r.status_code == 401
        r = c.post("/api/auth/password", json={"current": PW,
                                               "new": "new-pass-456"})
        assert r.status_code == 200
        assert c.get("/api/auth/me").json()["signed_in"] is True
        c.post("/api/auth/signout")
        assert c.post("/api/auth/signin", json={
            "email": "ana@example.test", "password": "new-pass-456"}
        ).status_code == 200


# ---------- gating ----------

def test_public_pages_stay_open(tiny_index):
    with client(tiny_index) as c:
        for path in ("/health", "/api/meta", "/api/trials",
                     f"/api/score/{QUERY}", f"/api/outcome/{QUERY}"):
            assert c.get(path).status_code == 200, path


def test_browse_and_live_need_sign_in(tiny_index):
    with client(tiny_index) as c:
        assert c.get("/api/browse").status_code == 401
        assert c.get(f"/api/live/{QUERY}").status_code == 401
        c.cookies.set(users.COOKIE, "forged.value")
        assert c.get("/api/browse").status_code == 401


def test_signing_in_does_not_unlock_claude(tiny_index, monkeypatch):
    monkeypatch.setenv("AGENT_PASSCODE", "local-test-code")
    with client(tiny_index) as c:
        signup(c)
        r = c.post("/api/explain/stream", json={"nct_id": QUERY})
        assert r.status_code == 401


# ---------- browse and live scores ----------

def test_browse_every_split_with_scores(tiny_index):
    with client(tiny_index) as c:
        signup(c)
        body = c.get("/api/browse").json()
        assert body["total"] == len(tiny_index.table)       # all splits
        assert {t["split"] for t in body["trials"]} >= {"train", "val",
                                                        "test"}
        assert body["trials"][0]["score"]["probability"] == 0.35
        assert "overall_status" not in body["trials"][0]     # no outcome
        test = c.get("/api/browse?split=test").json()
        assert {t["split"] for t in test["trials"]} == {"test"}
        assert c.get("/api/browse?split=training").json()["total"] == 13


def test_browse_queries(tiny_index):
    with client(tiny_index) as c:
        signup(c)
        ids = lambda q: [t["nct_id"] for t in c.get(  # noqa: E731
            "/api/browse", params={"q": q}).json()["trials"]]
        assert ids(QUERY.lower()) == [QUERY]
        assert set(ids("NCT9100")) == {f"NCT9100000{i}" for i in range(6)}
        assert set(ids("NCT92000002-NCT92000004")) == {
            "NCT92000002", "NCT92000003", "NCT92000004"}
        assert set(ids("92000004 to 92000002")) == {
            "NCT92000002", "NCT92000003", "NCT92000004"}
        assert ids("completed trial 3") == ["NCT92000003"]
        assert ids("no such words here") == []
        page = c.get("/api/browse", params={"limit": 5, "offset": 5}).json()
        assert len(page["trials"]) == 5 and page["offset"] == 5
        assert c.get("/api/browse", params={"split": "x"}).status_code == 422
        assert c.get("/api/browse",
                     params={"q": "x" * 201}).status_code == 422


def test_live_score_and_details(tiny_index, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_PREDICTIONS_DIR", str(tmp_path / "pred"))
    monkeypatch.setenv("AGENT_MODEL_VERSION", "9")
    with client(tiny_index) as c:
        signup(c)
        r = c.get(f"/api/live/{QUERY.lower()}")
        assert r.status_code == 200
        body = r.json()
        assert body["nct_id"] == QUERY and body["split"] == "test"
        assert body["score"]["probability"] == 0.35
        assert body["model_version"] == "9" and body["scored_at"]
        assert body["title"] == "Query trial"
        assert body["design"]["n_exclusion"] == 20
        assert "overall_status" not in body and "why_stopped" not in body
        assert c.get("/api/live/NCT00000000").status_code == 404
        assert c.get("/api/live/abc").status_code == 422
    logged = list((tmp_path / "pred").rglob("*.json"))
    assert len(logged) == 1
    assert json.loads(logged[0].read_text())["source"] == "live"


def test_account_pages_are_served(tiny_index):
    with client(tiny_index) as c:
        for path in ("/signin", "/signup", "/forgot", "/account"):
            r = c.get(path)
            assert r.status_code == 200 and "auth-card" in r.text
