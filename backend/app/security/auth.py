"""Password hashing (Argon2) and opaque database-backed session helpers."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status

from app.config import Settings, get_settings
from app.db import get_db

_password_hasher = PasswordHasher()


@dataclass(frozen=True)
class AuthenticatedUser:
    """Minimal authenticated user identity injected into route handlers."""

    id: str
    email: str
    created_at: str


def utc_now() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of a session token for database storage.

    Storing only the hash ensures that a database leak cannot be used to
    impersonate active user sessions.
    """
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(
    conn: sqlite3.Connection,
    user_id: str,
    ttl_hours: int,
) -> tuple[str, datetime]:
    """Create a new opaque session token and persist only its hash."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    now = utc_now()
    expires_at = now + timedelta(hours=ttl_hours)

    conn.execute(
        """
        INSERT INTO sessions (id, user_id, token_hash, created_at, expires_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (str(uuid.uuid4()), user_id, token_hash, now.isoformat(), expires_at.isoformat()),
    )
    conn.commit()
    return raw_token, expires_at


def delete_session(conn: sqlite3.Connection, raw_token: str) -> None:
    """Revoke a session by deleting its hashed token from SQLite."""
    token_hash = hash_session_token(raw_token)
    conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    conn.commit()


def cleanup_expired_sessions(conn: sqlite3.Connection) -> int:
    """Delete expired session rows so the sessions table stays bounded."""
    cur = conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (utc_now().isoformat(),))
    conn.commit()
    return cur.rowcount


def lookup_user_by_token(conn: sqlite3.Connection, raw_token: str) -> AuthenticatedUser | None:
    """Return the user for a valid, non-expired session token, or None."""
    if not raw_token:
        return None

    token_hash = hash_session_token(raw_token)
    row = conn.execute(
        """
        SELECT u.id, u.email, u.created_at, s.id AS session_id, s.expires_at
        FROM sessions s
        JOIN users u ON u.id = s.user_id
        WHERE s.token_hash = ?
        """,
        (token_hash,),
    ).fetchone()

    if row is None:
        return None

    expires_at = datetime.fromisoformat(row["expires_at"])
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)

    if expires_at <= utc_now():
        conn.execute("DELETE FROM sessions WHERE id = ?", (row["session_id"],))
        conn.commit()
        return None

    return AuthenticatedUser(id=row["id"], email=row["email"], created_at=row["created_at"])


def get_current_user(
    request: Request,
    settings: Settings = Depends(get_settings),
    conn: sqlite3.Connection = Depends(get_db),
) -> AuthenticatedUser:
    """FastAPI dependency enforcing a valid session cookie on protected routes."""
    raw_token = request.cookies.get(settings.session_cookie_name, "")
    user = lookup_user_by_token(conn, raw_token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return user
