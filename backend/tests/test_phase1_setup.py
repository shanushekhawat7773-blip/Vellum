"""Phase 1 tests: config, database schema, auth/session flow, headers, and privacy-safe logs."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import get_connection
from app.security.auth import hash_session_token, verify_password


def test_health_endpoint_returns_safe_metadata_and_headers(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "gemini"
    assert body["is_external_llm"] is True
    assert "gemini_api_key" not in body
    assert "super-secret-test-key-do-not-leak" not in response.text

    assert response.headers.get("X-Request-ID")
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "no-referrer"


def test_external_llm_flag_matches_provider(test_settings: Settings) -> None:
    assert test_settings.is_external_llm is True
    local = test_settings.model_copy(update={"llm_provider": "ollama"})
    assert local.is_external_llm is False


def test_register_hashes_password_and_session_token(
    client: TestClient,
    test_settings: Settings,
) -> None:
    password = "CorrectHorseBattery99!"
    response = client.post(
        "/api/auth/register",
        json={"email": "  Alice@University.EDU  ", "password": password},
    )
    assert response.status_code == 201
    user = response.json()
    assert user["email"] == "alice@university.edu"
    assert "password" not in user
    assert "password_hash" not in user

    raw_cookie = response.cookies.get(test_settings.session_cookie_name)
    assert raw_cookie is not None
    set_cookie_header = response.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie_header
    assert "samesite=lax" in set_cookie_header

    with get_connection(test_settings.sqlite_path) as conn:
        user_row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()
        assert user_row is not None
        assert user_row["password_hash"] != password
        assert user_row["password_hash"].startswith("$argon2")
        assert verify_password(password, user_row["password_hash"]) is True

        session_row = conn.execute("SELECT token_hash FROM sessions WHERE user_id = ?", (user["id"],)).fetchone()
        assert session_row is not None
        assert session_row["token_hash"] != raw_cookie
        assert session_row["token_hash"] == hash_session_token(raw_cookie)


def test_duplicate_register_returns_409(client: TestClient) -> None:
    payload = {"email": "bob@university.edu", "password": "StrongPassword123"}
    assert client.post("/api/auth/register", json=payload).status_code == 201
    duplicate = client.post("/api/auth/register", json=payload)
    assert duplicate.status_code == 409


def test_invalid_credentials_payload_rejected(client: TestClient) -> None:
    assert client.post("/api/auth/register", json={"email": "not-an-email", "password": "StrongPassword123"}).status_code == 422
    assert client.post("/api/auth/register", json={"email": "c@uni.edu", "password": "short"}).status_code == 422


def test_login_and_generic_error_prevent_user_enumeration(client: TestClient) -> None:
    client.post("/api/auth/register", json={"email": "dora@uni.edu", "password": "ValidPassword123"})
    client.post("/api/auth/logout")

    unknown = client.post("/api/auth/login", json={"email": "ghost@uni.edu", "password": "ValidPassword123"})
    wrong_pw = client.post("/api/auth/login", json={"email": "dora@uni.edu", "password": "WrongPassword123"})

    assert unknown.status_code == 401
    assert wrong_pw.status_code == 401
    assert unknown.json()["detail"] == wrong_pw.json()["detail"]

    ok = client.post("/api/auth/login", json={"email": "dora@uni.edu", "password": "ValidPassword123"})
    assert ok.status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_logout_revokes_session(client: TestClient, test_settings: Settings) -> None:
    assert client.get("/api/auth/me").status_code == 401

    client.post("/api/auth/register", json={"email": "eve@uni.edu", "password": "ValidPassword123"})
    assert client.get("/api/auth/me").status_code == 200

    logout_resp = client.post("/api/auth/logout")
    assert logout_resp.status_code == 204
    assert client.get("/api/auth/me").status_code == 401

    with get_connection(test_settings.sqlite_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        assert count == 0


def test_expired_session_is_rejected_and_deleted(
    client: TestClient,
    test_settings: Settings,
) -> None:
    client.post("/api/auth/register", json={"email": "frank@uni.edu", "password": "ValidPassword123"})
    past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with get_connection(test_settings.sqlite_path) as conn:
        conn.execute("UPDATE sessions SET expires_at = ?", (past,))
        conn.commit()

    assert client.get("/api/auth/me").status_code == 401
    with get_connection(test_settings.sqlite_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0


def test_sqlite_cascade_delete_removes_user_data(
    client: TestClient,
    test_settings: Settings,
) -> None:
    resp = client.post("/api/auth/register", json={"email": "grace@uni.edu", "password": "ValidPassword123"})
    user_id = resp.json()["id"]
    now = datetime.now(timezone.utc).isoformat()

    with get_connection(test_settings.sqlite_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (id, user_id, filename, storage_path, size_bytes, page_count, sha256, status, created_at)
            VALUES ('doc-1', ?, 'notes.pdf', '/tmp/notes.pdf', 100, 1, 'abc', 'ready', ?)
            """,
            (user_id, now),
        )
        conn.execute(
            """
            INSERT INTO chunks (id, doc_id, user_id, page_number, chunk_index, chunk_size_config, text, char_start, char_end, token_count, created_at)
            VALUES ('chk-1', 'doc-1', ?, 1, 0, 500, 'sample', 0, 6, 1, ?)
            """,
            (user_id, now),
        )
        conn.commit()

        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()

        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE user_id = ?", (user_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (user_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE user_id = ?", (user_id,)).fetchone()[0] == 0


def test_logs_never_contain_passwords_or_tokens(
    client: TestClient,
    test_settings: Settings,
    caplog,
) -> None:
    secret_password = "UniquePlaintextPassword987!"
    with caplog.at_level(logging.INFO, logger="studyrag"):
        resp = client.post(
            "/api/auth/register",
            json={"email": "heidi@uni.edu", "password": secret_password},
        )
    raw_token = resp.cookies.get(test_settings.session_cookie_name, "")
    log_text = "\n".join(record.getMessage() for record in caplog.records)

    assert secret_password not in log_text
    assert raw_token not in log_text
    assert test_settings.gemini_api_key not in log_text
