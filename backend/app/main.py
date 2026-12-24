"""FastAPI application factory, middleware, routers, and health endpoint."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.evaluation import router as evaluation_router
from app.config import Settings, get_settings
from app.db import init_db
from app.logging_config import configure_logging, get_logger, request_id_var
from app.services import AppServices, build_services

logger = get_logger("app")


def create_app(
    settings_override: Settings | None = None,
    services_override: AppServices | None = None,
) -> FastAPI:
    """Create and configure a StudyRAG FastAPI application instance."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        settings.ensure_data_dirs()
        init_db(settings.sqlite_path)
        if services_override is None:
            app_instance.state.services = build_services(settings)
        logger.info(
            "app_started",
            extra={
                "environment": settings.environment,
                "llm_provider": settings.llm_provider,
                "is_external_llm": settings.is_external_llm,
            },
        )
        yield
        logger.info("app_stopped")

    app = FastAPI(
        title="Vellum API",
        version="0.2.0",
        description="Course PDF Q&A with grounded citations, retrieval evaluation, and tenant isolation.",
        lifespan=lifespan,
    )

    app.state.services = services_override or build_services(settings)
    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context_and_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            request_id_var.reset(token)

        # Privacy-safe log: route path & timing only, never bodies or query strings.
        logger.info(
            "http_request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "request_id": req_id,
            },
        )

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-XSS-Protection"] = "0"
        return response

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, object]:
        """Return service readiness and non-secret runtime metadata."""
        return {
            "status": "ok",
            "version": app.version,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.active_llm_model,
            "is_external_llm": settings.is_external_llm,
            "gemini_configured": bool(settings.gemini_api_key.strip()),
            "ollama_model": settings.ollama_model,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "retrievers": app.state.services.available_retrievers(),
            "max_upload_mb": settings.max_upload_mb,
            "max_pdf_pages": settings.max_pdf_pages,
            "default_chunk_size": settings.default_chunk_size,
        }

    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(evaluation_router)
    return app


app = create_app()
