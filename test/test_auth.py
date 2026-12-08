from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server import auth
from server import db as dbmod


def test_password_roundtrip():
    hashed = auth.hash_password("hello-world")
    assert auth.verify_password("hello-world", hashed)
    assert not auth.verify_password("nope", hashed)


def test_seed_admin_and_login(tmp_path: Path, monkeypatch):
    db = tmp_path / "u.db"
    monkeypatch.setenv("ADMIN_USERNAME", "boss")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret1")
    auth.ensure_auth_tables(db)
    user = auth.seed_admin_from_env(db)
    assert user["username"] == "boss"
    assert user["role"] == "admin"
    again = auth.seed_admin_from_env(db)
    assert again["id"] == user["id"]

    public, token = auth.login("boss", "secret1", path=db)
    assert public["role"] == "admin"
    assert auth.session_user(token, path=db)["username"] == "boss"

    with pytest.raises(ValueError):
        auth.login("boss", "wrong", path=db)


def test_read_role_is_below_admin(tmp_path: Path, monkeypatch):
    db = tmp_path / "rbac.db"
    monkeypatch.setenv("ADMIN_USERNAME", "boss")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret1")
    auth.ensure_auth_tables(db)
    auth.seed_admin_from_env(db)
    viewer = auth.create_user("viewer", "secret1", "read", path=db)
    assert auth.role_at_least(viewer["role"], "read")
    assert not auth.role_at_least(viewer["role"], "admin")


@pytest.fixture()
def authed_client(tmp_path: Path, monkeypatch):
    db = tmp_path / "http.db"
    monkeypatch.setenv("ADMIN_USERNAME", "boss")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret1")
    monkeypatch.setenv("WHISPER_SKIP_WARMUP", "1")
    monkeypatch.setenv("ASTERISK_ENABLED", "0")
    monkeypatch.setattr(dbmod, "DB_PATH", db)

    @contextmanager
    def connect_tmp(path=None):
        dbmod.ensure_db(db)
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    monkeypatch.setattr(dbmod, "connect", connect_tmp)
    monkeypatch.setattr(auth, "connect", connect_tmp)
    auth.ensure_auth_tables(db)
    auth.seed_admin_from_env(db)

    with TestClient(app_module()) as client:
        yield client, db


def app_module():
    from server.app import app

    return app


def test_login_cookie_and_rbac(authed_client):
    client, db = authed_client

    denied = client.get("/api/admin/dashboard")
    assert denied.status_code == 401
    home = client.get("/", follow_redirects=False)
    assert home.status_code in {302, 307}
    assert "/login" in (home.headers.get("location") or "")
    assert client.get("/api/health").status_code == 401
    assert client.get("/api/metrics").status_code == 401

    bad = client.post("/api/auth/login", json={"username": "boss", "password": "nope"})
    assert bad.status_code == 401

    ok = client.post(
        "/api/auth/login",
        json={"username": "boss", "password": "secret1"},
    )
    assert ok.status_code == 200
    assert ok.json()["user"]["role"] == "admin"
    assert auth.COOKIE_NAME in ok.cookies

    me = client.get("/api/auth/me")
    assert me.json()["authenticated"] is True
    assert client.get("/api/admin/dashboard").status_code == 200
    assert client.get("/api/admin/settings").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    auth.create_user("viewer", "secret1", "read", path=db)
    client.post("/api/auth/logout")
    assert (
        client.post(
            "/api/auth/login",
            json={"username": "viewer", "password": "secret1"},
        ).status_code
        == 200
    )
    assert client.get("/api/admin/settings").status_code == 403
    assert client.get("/api/admin/calls").status_code == 200
    assert client.get("/api/admin/users").status_code == 403


def test_share_links_stay_anonymous(authed_client):
    client, _db = authed_client
    # Unknown uuid → 404 from the share handler, never a login challenge.
    page = client.get(
        "/calls/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        follow_redirects=False,
    )
    assert page.status_code == 404
    api = client.get("/api/calls/share/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    assert api.status_code == 404
    assert client.get("/login").status_code == 200
    assert client.get("/static/login.js?v=1").status_code == 200


def test_localhost_pages_redirect_to_127(authed_client):
    client, _db = authed_client
    page = client.get("/", headers={"Host": "localhost:8000"}, follow_redirects=False)
    assert page.status_code == 307
    assert "127.0.0.1:8000" in (page.headers.get("location") or "")
    login = client.get(
        "/login", headers={"Host": "localhost:8000"}, follow_redirects=False
    )
    assert login.status_code == 307
    assert "127.0.0.1:8000/login" in (login.headers.get("location") or "")


def test_auth_refresh_rewrites_cookie(authed_client):
    client, db = authed_client
    assert client.post("/api/auth/refresh").status_code == 401
    assert (
        client.post(
            "/api/auth/login",
            json={"username": "boss", "password": "secret1"},
        ).status_code
        == 200
    )
    token = client.cookies.get(auth.COOKIE_NAME)
    assert token
    with dbmod.connect(db) as conn:
        conn.execute(
            "UPDATE sessions SET expires_at = ?",
            ("2020-01-01T00:00:00+00:00",),
        )
    # Expired DB session → 401
    assert client.post("/api/auth/refresh").status_code == 401

    assert (
        client.post(
            "/api/auth/login",
            json={"username": "boss", "password": "secret1"},
        ).status_code
        == 200
    )
    refreshed = client.post("/api/auth/refresh")
    assert refreshed.status_code == 200
    assert refreshed.json()["authenticated"] is True
    assert auth.COOKIE_NAME in refreshed.cookies
    assert client.get("/api/calls/live").status_code == 200
