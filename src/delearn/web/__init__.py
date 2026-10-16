"""Same-origin static learner interface and private browser authentication."""

import hashlib
import hmac
from pathlib import Path

from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

STATIC = Path(__file__).parent / "static"
COOKIE = "delearn_browser"
PUBLIC = {"/", "/ui/login", "/health"}


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    secret: str = Field(max_length=4096)


def browser_token(secret):
    return hmac.new(
        secret.encode(), b"local-browser-session-v1", hashlib.sha256
    ).hexdigest()


def authenticated(request, secret):
    authorization = request.headers.get("authorization", "")
    bearer = hmac.compare_digest(authorization.encode(), ("Bearer " + secret).encode())
    cookie = request.cookies.get(COOKIE, "")
    return bearer or hmac.compare_digest(
        cookie.encode(), browser_token(secret).encode()
    )


def mount_ui(app, secret):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/ui/login", include_in_schema=False)
    def login(body: Login):
        if not hmac.compare_digest(body.secret.encode(), secret.encode()):
            return JSONResponse(
                {
                    "code": "unauthorized",
                    "message": "Перевірте локальний ключ доступу.",
                },
                401,
            )
        response = JSONResponse({"status": "ok"})
        # HTTP is intentional for loopback. No provider credential or app secret is
        # returned; the purpose-bound token survives a backend restart.
        response.set_cookie(
            COOKIE, browser_token(secret), httponly=True, samesite="strict"
        )
        return response

    @app.post("/ui/logout", include_in_schema=False)
    def logout():
        response = JSONResponse({"status": "ok"})
        response.delete_cookie(COOKIE)
        return response
