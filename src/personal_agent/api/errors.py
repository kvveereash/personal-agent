"""One error envelope for every failure: {"error": {"code", "message"}}. Messages are fixed sentences or the engine's
own visitor-safe text; never an exception's text, a traceback, a query, a key, a URL or a provider's message.
Validation errors name the field and the problem, never the value that was sent."""

from __future__ import annotations

import logging
import math

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from personal_agent.api import error_log

log = logging.getLogger("personal_agent.api")

STATUS_CODES = {400: "bad_request", 401: "not_signed_in", 403: "forbidden", 404: "not_found",
                405: "method_not_allowed", 409: "busy", 413: "too_large", 422: "invalid_request",
                429: "too_many_requests", 503: "unavailable"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after_s: float | None = None):
        super().__init__(code)
        self.status, self.code, self.message = status, code, message
        self.retry_after_s = retry_after_s


def envelope(status: int, code: str, message: str, request: Request | None = None,
             retry_after_s: float | None = None) -> JSONResponse:
    headers = {}
    if retry_after_s is not None:
        headers["Retry-After"] = str(max(1, math.ceil(retry_after_s)))
    request_id = getattr(getattr(request, "state", None), "request_id", None)
    if request_id:
        headers["X-Request-ID"] = request_id
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return envelope(exc.status, exc.code, exc.message, request, exc.retry_after_s)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        code = STATUS_CODES.get(exc.status_code, "error")
        message = {404: "Not found.", 405: "That method isn't allowed here."}.get(exc.status_code,
                                                                                  "The request failed.")
        return envelope(exc.status_code, code, message, request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        fields = sorted({".".join(str(p) for p in e.get("loc", ())[1:]) or "request" for e in exc.errors()})
        return envelope(422, "invalid_request", "Check these fields: " + ", ".join(fields) + ".", request)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        # what and where, never the exception's text or the raw path (a note's name travels in it): api/error_log.py
        error_log.unhandled(exc, request.scope, getattr(request.state, "request_id", None))
        return envelope(500, "internal", "Something went wrong on our side. Nothing was changed; please try again.",
                        request)
