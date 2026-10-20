"""Loopback-only authenticated FastAPI boundary; no provider credentials reach JSON."""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from delearn.api.models import (
    SKILL_LABELS,
    AckInput,
    AnswerInput,
    FlagInput,
    PredictorConfig,
    ScopeInput,
    SessionInput,
)
from delearn.api.service import Application
from delearn.domain.contracts import require
from delearn.learning.predictor import FrozenHLR
from delearn.storage.repository import Conflict, StalePresentation
from delearn.web import PUBLIC, authenticated, mount_ui


MAX_REQUEST_BYTES = 16 * 1024


class BoundedBody:
    """Read at most the permitted bytes before invoking any HTTP handler."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def reject():
            response = JSONResponse(
                {"code": "request_too_large", "message": "Завеликий запит."}, 413
            )
            await response(scope, receive, send)

        length = Headers(scope=scope).get("content-length")
        if length is not None:
            significant = length.lstrip("0") or "0"
            if (
                not length.isascii()
                or not length.isdecimal()
                or len(significant) > len(str(MAX_REQUEST_BYTES))
                or int(significant) > MAX_REQUEST_BYTES
            ):
                return await reject()
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                return await reject()
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(application: Application, secret: str, *, allowed_origins=()):
    require(
        len(secret) >= 32 and secret.isascii(),
        "Configure a local application secret of at least 32 ASCII characters",
    )
    app = FastAPI(
        title="Adaptive German learning",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.application = application
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"],
    )

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        path = request.url.path
        public = path in PUBLIC or path.startswith("/static/")
        if not public and not authenticated(request, secret):
            return JSONResponse(
                {"code": "unauthorized", "message": "Потрібна авторизація."}, 401
            )
        # Fetching the next exercise reserves a presentation and updates the session.
        stateful_get = request.method == "GET" and re.fullmatch(
            r"/sessions/[^/]+/next/?", path
        )
        if path != "/health" and (
            request.method not in {"GET", "HEAD", "OPTIONS"} or stateful_get
        ):
            origin = request.headers.get("origin")
            same_origin = str(request.base_url).rstrip("/")
            if (
                origin is not None and origin not in {same_origin, *allowed_origins}
            ) or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(
                    {"code": "cross_origin", "message": "Міжсайтовий запит відхилено."},
                    403,
                )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        # Pydantic's raw error object can contain submitted text. Do not echo it.
        return JSONResponse(
            {"code": "invalid_request", "message": "Перевірте поля запиту."}, 422
        )

    @app.exception_handler(ValueError)
    async def invalid_value(request, exc):
        code = (
            "stale_presentation"
            if isinstance(exc, StalePresentation)
            else "conflict"
            if isinstance(exc, Conflict)
            else "invalid_request"
        )
        return JSONResponse(
            {"code": code, "message": "Запит несумісний із поточним станом."},
            409 if isinstance(exc, Conflict) else 422,
        )

    @app.exception_handler(KeyError)
    async def not_found(request, exc):
        return JSONResponse({"code": "not_found", "message": "Запис не знайдено."}, 404)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/readiness")
    def readiness():
        store = application.store()
        with store.connection() as db:
            ready = len(application.inventory(db))
        return {
            "status": "ready",
            "ready_items": ready,
            "predictor_artifact_sha256": application.predictor.artifact_sha256,
            "inference_mode": application.explanation.client.mode
            if application.explanation
            else "off",
        }

    @app.post("/sessions", status_code=201)
    def create_session(body: SessionInput):
        return application.create_session(body)

    @app.get("/sessions/{session_id}")
    def session_status(session_id: str):
        return application.session_status(session_id)

    @app.get("/sessions/{session_id}/next")
    def next_item(session_id: str):
        status, body = application.next(session_id)
        return (
            Response(status_code=204) if status == 204 else JSONResponse(body, status)
        )

    @app.get("/sessions/{session_id}/summary")
    def summary(session_id: str):
        status = application.session_status(session_id)
        with application.store().connection() as db:
            import json

            results = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT r.body FROM app_results r JOIN answers a USING(answer_id) JOIN app_presentations p USING(presentation_id) WHERE p.session_id=?",
                    (session_id,),
                )
            ]
        return {
            **status,
            "budget_min": status["budget_seconds"] / 60,
            "items_answered": len(results),
            "items_correct": sum(r["verdict"] == "correct" for r in results),
            "strengthened": [
                r["skill"]
                for r in results
                if r["skill"]["after"] > r["skill"]["before"]
            ],
            "weakened": [
                r["skill"]
                for r in results
                if r["skill"]["after"] < r["skill"]["before"]
            ],
            "next_review": None,
        }

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str):
        with application.store().connection() as db:
            row = db.execute(
                "SELECT status,reason FROM app_content_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError("job")
        return {"job_id": job_id, "status": row["status"], "reason": row["reason"]}

    @app.post("/answers")
    def submit(
        body: AnswerInput, idempotency_key: str = Header(min_length=1, max_length=200)
    ):
        return application.submit(body, idempotency_key)

    @app.get("/answers/{answer_id}")
    def answer(answer_id: str):
        return application.store().result(answer_id)

    @app.post("/feedback/{answer_id}/ack")
    def acknowledge(answer_id: str, body: AckInput):
        return application.acknowledge(answer_id, body)

    @app.post("/answers/{answer_id}/explanation")
    def explanation(answer_id: str):
        result = application.store().result(answer_id)
        if application.explanation:
            return application.explanation.explain(result)
        return {
            "diagnosis_id": result["diagnosis_id"],
            "outcome": result["verdict"],
            "key": result["filled"],
            "deterministic": result["explanation"],
            "explanation_uk": None,
            "source": "deterministic",
            "reason": "inference_disabled",
            "call_id": None,
        }

    @app.post("/bank/{item_id}/flag")
    def flag(item_id: str, body: FlagInput):
        return application.flag(item_id, body)

    @app.post("/scope/parse")
    def scope(body: ScopeInput):
        # Thin deterministic catalog demo; no inferred unseen item or arbitrary tag.
        text = " ".join(body.text.casefold().split())
        aliases = {
            "jobcenter": "work",
            "arzt": "appointments",
            "житло": "housing",
            "покупки": "shopping",
            "подорож": "travel",
        }
        topics = sorted({topic for word, topic in aliases.items() if word in text})
        skills = sorted(
            skill for skill, label in SKILL_LABELS.items()
            if skill in text or " " + " ".join(label.casefold().split()) + " " in " " + text + " "
        )
        return {
            "topics": topics,
            "skills": skills,
            "unresolved": bool(text) and not (topics or skills),
            "allowed_topics": [
                "general",
                "appointments",
                "work",
                "housing",
                "shopping",
                "travel",
            ],
            "allowed_skills": list(SKILL_LABELS),
            "skill_labels": SKILL_LABELS,
        }

    @app.get("/progress")
    def progress():
        return application.progress()

    @app.post("/state/replay")
    def replay():
        return application.store().verify_replay()

    mount_ui(app, secret)
    # Outermost HTTP guard: even public/GET/bodyless routes cannot bypass it.
    app.add_middleware(BoundedBody)
    return app


def from_environment():
    config = PredictorConfig.model_validate_json(
        Path(os.environ["APP_PREDICTOR_CONFIG"]).read_text(encoding="utf-8")
    )
    from delearn.knowledge.artifacts import ModelArtifact

    model = ModelArtifact.model_validate_json(
        (Path(config.model_directory) / "model.json").read_text(encoding="utf-8")
    )
    require(
        model.model_id == config.model_id,
        "Configured model family differs from frozen artifact",
    )
    predictor = FrozenHLR.load(
        Path(config.model_directory),
        config.encodings,
        expected_sha256=config.model_sha256,
        calibration=config.calibration,
    )
    application = Application(
        Path(os.environ.get("APP_DB") or "runs/app.sqlite"), predictor
    )
    if os.environ.get("APP_LLM_CONFIG"):
        import json

        from delearn.api.explanations import Explanations
        from delearn.generation.ledger import Ledger
        from delearn.generation.llm import PortableClient, ReplayCache, Route

        raw = json.loads(Path(os.environ["APP_LLM_CONFIG"]).read_text(encoding="utf-8"))
        store = application.store()
        ledger = Ledger(store)
        ledger.configure(raw["cap_usd"])
        mode = os.environ.get("APP_LLM_MODE") or "off"
        cache = (
            ReplayCache(Path(os.environ["APP_LLM_CACHE"]))
            if os.environ.get("APP_LLM_CACHE")
            else None
        )
        application.explanation = Explanations(
            store,
            Route.model_validate(raw["explanation"]),
            PortableClient(ledger, mode=mode, cache=cache),
        )
        ledger.recover(application.clock())
    return create_app(
        application,
        os.environ["APP_SECRET"],
        allowed_origins=tuple(
            filter(None, os.environ.get("APP_ALLOWED_ORIGINS", "").split(","))
        ),
    )
