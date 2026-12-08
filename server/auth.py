"""Users, cookie sessions, and RBAC (read / admin)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, Request, Response

from server.db import connect, ensure_db, row_to_dict

logger = logging.getLogger(__name__)

ROLE_READ = "read"
ROLE_ADMIN = "admin"
ROLES = frozenset({ROLE_READ, ROLE_ADMIN})

COOKIE_NAME = "hlb_session"
SESSION_DAYS = 7
PBKDF2_ITERS = 210_000

USERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  username TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'read',
  is_active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt_bytes = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        (password or "").encode("utf-8"),
        salt_bytes,
        PBKDF2_ITERS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERS}${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters_s, salt_hex, digest_hex = (stored or "").split("$", 3)
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    try:
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    got = hashlib.pbkdf2_hmac(
        "sha256",
        (password or "").encode("utf-8"),
        salt,
        iters,
    )
    return hmac.compare_digest(got, expected)


def ensure_auth_tables(path: Path | None = None) -> None:
    ensure_db(path)
    with connect(path) as conn:
        conn.executescript(USERS_SCHEMA)


def public_user(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "id": row.get("id") or "",
        "username": row.get("username") or "",
        "role": row.get("role") or ROLE_READ,
        "is_active": bool(row.get("is_active", 1)),
        "created_at": row.get("created_at") or "",
        "updated_at": row.get("updated_at") or "",
    }


def get_user_by_username(username: str, path: Path | None = None) -> Optional[dict]:
    name = (username or "").strip().lower()
    if not name:
        return None
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE lower(username) = ?", (name,)
        ).fetchone()
    return row_to_dict(row)


def get_user_by_id(user_id: str, path: Path | None = None) -> Optional[dict]:
    uid = (user_id or "").strip()
    if not uid:
        return None
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return row_to_dict(row)


def list_users(path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM users ORDER BY lower(username)"
        ).fetchall()
    return [public_user(row_to_dict(r)) for r in rows if r]


def create_user(
    username: str,
    password: str,
    role: str = ROLE_READ,
    *,
    path: Path | None = None,
) -> dict:
    name = (username or "").strip()
    if len(name) < 2:
        raise ValueError("username too short")
    if len(password or "") < 6:
        raise ValueError("password too short")
    role_norm = (role or ROLE_READ).strip().lower()
    if role_norm not in ROLES:
        raise ValueError("invalid role")
    if get_user_by_username(name, path=path):
        raise ValueError("username taken")
    now = _iso(_now())
    user = {
        "id": str(uuid.uuid4()),
        "username": name,
        "password_hash": hash_password(password),
        "role": role_norm,
        "is_active": 1,
        "created_at": now,
        "updated_at": now,
    }
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO users (id, username, password_hash, role, is_active, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                user["username"],
                user["password_hash"],
                user["role"],
                user["is_active"],
                user["created_at"],
                user["updated_at"],
            ),
        )
    return public_user(user) or {}


def update_user(
    user_id: str,
    *,
    role: str | None = None,
    password: str | None = None,
    is_active: bool | None = None,
    path: Path | None = None,
) -> Optional[dict]:
    row = get_user_by_id(user_id, path=path)
    if not row:
        return None
    if role is not None:
        role_norm = role.strip().lower()
        if role_norm not in ROLES:
            raise ValueError("invalid role")
        row["role"] = role_norm
    if password is not None and password != "":
        if len(password) < 6:
            raise ValueError("password too short")
        row["password_hash"] = hash_password(password)
    if is_active is not None:
        row["is_active"] = 1 if is_active else 0
    row["updated_at"] = _iso(_now())
    with connect(path) as conn:
        conn.execute(
            """
            UPDATE users
            SET password_hash = ?, role = ?, is_active = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                row["password_hash"],
                row["role"],
                int(row["is_active"]),
                row["updated_at"],
                user_id,
            ),
        )
        if is_active is False:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    return public_user(row)


def seed_admin_from_env(path: Path | None = None) -> Optional[dict]:
    """Create the bootstrap admin once from ADMIN_USERNAME / ADMIN_PASSWORD."""
    ensure_auth_tables(path)
    username = (os.getenv("ADMIN_USERNAME") or "").strip()
    password = os.getenv("ADMIN_PASSWORD") or ""
    if not username or not password:
        logger.warning("ADMIN_USERNAME / ADMIN_PASSWORD unset — no bootstrap admin")
        return None
    existing = get_user_by_username(username, path=path)
    if existing:
        return public_user(existing)
    user = create_user(username, password, ROLE_ADMIN, path=path)
    logger.info("bootstrap admin ready (%s)", username)
    return user


def create_session(user_id: str, path: Path | None = None) -> str:
    token = secrets.token_urlsafe(32)
    now = _now()
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (token, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token, user_id, _iso(now), _iso(now + timedelta(days=SESSION_DAYS))),
        )
    return token


def delete_session(token: str, path: Path | None = None) -> None:
    tok = (token or "").strip()
    if not tok:
        return
    with connect(path) as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))


def purge_expired_sessions(path: Path | None = None) -> int:
    now = _iso(_now())
    with connect(path) as conn:
        cur = conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        return int(cur.rowcount or 0)


def session_user(token: str, path: Path | None = None) -> Optional[dict]:
    tok = (token or "").strip()
    if not tok:
        return None
    now = _iso(_now())
    with connect(path) as conn:
        row = conn.execute(
            """
            SELECT u.*
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ? AND s.expires_at >= ? AND u.is_active = 1
            """,
            (tok, now),
        ).fetchone()
        if row is None:
            conn.execute("DELETE FROM sessions WHERE token = ?", (tok,))
            return None
        # Sliding expiry
        conn.execute(
            "UPDATE sessions SET expires_at = ? WHERE token = ?",
            (_iso(_now() + timedelta(days=SESSION_DAYS)), tok),
        )
    return row_to_dict(row)


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=SESSION_DAYS * 24 * 60 * 60,
        path="/",
    )


def renew_session_cookie(response: Response, request: Request) -> Optional[str]:
    """Rewrite cookie max-age + slide DB expiry for an existing session token."""
    token = (request.cookies.get(COOKIE_NAME) or "").strip()
    if not token:
        return None
    user = session_user(token)
    if not user:
        return None
    set_session_cookie(response, token)
    return token


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/")


def request_user(request: Request, path: Path | None = None) -> Optional[dict]:
    token = request.cookies.get(COOKIE_NAME) or ""
    return session_user(token, path=path)


def role_at_least(role: str, needed: str) -> bool:
    order = {ROLE_READ: 1, ROLE_ADMIN: 2}
    return order.get((role or "").lower(), 0) >= order.get((needed or "").lower(), 99)


def require_user(request: Request, *, min_role: str = ROLE_READ) -> dict:
    user = request_user(request)
    if not user or not user.get("is_active", 1):
        raise HTTPException(status_code=401, detail="login required")
    if not role_at_least(str(user.get("role") or ""), min_role):
        raise HTTPException(status_code=403, detail="forbidden")
    return user


def login(username: str, password: str, path: Path | None = None) -> tuple[dict, str]:
    user = get_user_by_username(username, path=path)
    if not user or not user.get("is_active", 1):
        raise ValueError("bad credentials")
    if not verify_password(password, str(user.get("password_hash") or "")):
        raise ValueError("bad credentials")
    token = create_session(str(user["id"]), path=path)
    return public_user(user) or {}, token
