"""Authentication endpoints: register, login, logout, and current user."""

from __future__ import annotations

import re
import sqlite3
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings
from app.db import get_db
from app.logging_config import get_logger
from app.security.auth import (
    AuthenticatedUser,
    cleanup_expired_sessions,
    create_session,
    delete_session,
    get_current_user,
    hash_password,
    utc_now,
    verify_password,
)
from app.security.rate_limit import rate_limiter

router = APIRouter(prefix="/api/auth", tags=["auth"])
logger = get_logger("api.auth")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthCredentials(BaseModel):
    """Request payload for registration and login."""

    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_and_validate_email(cls, value: str) -> str:
        """Lowercase, strip, and perform basic structural email validation."""
        cleaned = value.strip().lower()
        if not _EMAIL_RE.match(cleaned):
            raise ValueError("Please provide a valid email address.")
        return cleaned


class UserResponse(BaseModel):
    """Public representation of the authenticated user."""

    id: str
    email: str
    created_at: str


def _set_session_cookie(response: Response, raw_token: str, settings: Settings) -> None:
    """Attach the opaque session token as an HttpOnly SameSite=Lax cookie."""
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: AuthCredentials,
    request: Request,
    response: Response,
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    """Create a new user account and immediately start a session."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"auth:register:{client_ip}", max_requests=10, window_seconds=60)
    cleanup_expired_sessions(conn)

    user_id = str(uuid.uuid4())
    created_at = utc_now().isoformat()
    password_hash = hash_password(payload.password)

    try:
        conn.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, payload.email, password_hash, created_at),
        )
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    raw_token, _ = create_session(conn, user_id, settings.session_ttl_hours)
    _set_session_cookie(response, raw_token, settings)
    logger.info("user_registered", extra={"user_id": user_id})
    return UserResponse(id=user_id, email=payload.email, created_at=created_at)


@router.post("/login", response_model=UserResponse)
def login(
    payload: AuthCredentials,
    request: Request,
    response: Response,
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    """Verify credentials and issue an HttpOnly session cookie."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"auth:login:{client_ip}", max_requests=15, window_seconds=60)
    cleanup_expired_sessions(conn)

    row = conn.execute(
        "SELECT id, email, password_hash, created_at FROM users WHERE email = ?",
        (payload.email,),
    ).fetchone()

    # Use one generic error message to avoid leaking whether an email exists.
    if row is None or not verify_password(payload.password, row["password_hash"]):
        logger.warning("login_failed")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    raw_token, _ = create_session(conn, row["id"], settings.session_ttl_hours)
    _set_session_cookie(response, raw_token, settings)
    logger.info("user_logged_in", extra={"user_id": row["id"]})
    return UserResponse(id=row["id"], email=row["email"], created_at=row["created_at"])


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def logout(
    request: Request,
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Revoke the active session token and clear the session cookie."""
    raw_token = request.cookies.get(settings.session_cookie_name)
    if raw_token:
        delete_session(conn, raw_token)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(key=settings.session_cookie_name, path="/")
    logger.info("user_logged_out")
    return response


@router.get("/me", response_model=UserResponse)
def me(current_user: AuthenticatedUser = Depends(get_current_user)) -> UserResponse:
    """Return the currently authenticated user's profile."""
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        created_at=current_user.created_at,
    )
