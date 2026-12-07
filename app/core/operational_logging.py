import json
import logging
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.errors import internal_error


logger = logging.getLogger("fraud_api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.propagate = False

HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS", "PATCH", "CONNECT", "TRACE"}


def log_event(event: str, severity: int = logging.INFO, **fields):
    logger.log(severity, json.dumps({"event": event, "severity": logging.getLevelName(severity), **fields}))


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        started = perf_counter()
        status = None

        async def send_with_id(message: Message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            state["error_category"] = "internal_error"
            if status is not None:
                # The status is already on the wire. Abort without exposing the original traceback.
                raise RuntimeError("Response failed after headers were sent") from None
            await internal_error(scope)(scope, receive, send_with_id)
        finally:
            method = scope["method"]
            category = state.get("error_category")
            if status == 503 and category is None:
                category = "model_unavailable"
            severity = logging.ERROR if category == "internal_error" else logging.INFO
            log_event(
                "request_completed", severity, request_id=request_id,
                method=method if method in HTTP_METHODS else "OTHER",
                route=getattr(scope.get("route"), "path", None), status=status,
                latency_ms=round((perf_counter() - started) * 1000, 3), error_category=category,
            )
