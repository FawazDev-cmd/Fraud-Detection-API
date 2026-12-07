from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import Scope

from app.api.schemas import FEATURES


HTTP_ERRORS = {
    400: ("invalid_json", "The request body must contain valid JSON."),
    404: ("not_found", "The requested resource was not found."),
    405: ("method_not_allowed", "That HTTP method is not supported here."),
    415: ("unsupported_media_type", "Use application/json or an application/*+json media type."),
    422: ("numeric_overflow", "The model cannot process these numeric feature values."),
    503: ("model_unavailable", "The model is not ready."),
}


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    fields: list[list[str]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def error_response(scope: Scope, status: int, code: str, message: str, *, fields=None, headers=None):
    state = scope["state"]
    state["error_category"] = code
    detail = ErrorDetail(code=code, message=message, request_id=state["request_id"], fields=fields)
    body = ErrorResponse(error=detail).model_dump(exclude_none=True)
    return JSONResponse(body, status_code=status, headers=headers)


def internal_error(scope: Scope):
    return error_response(scope, 500, "internal_error", "An internal error occurred.")


async def handle_validation_error(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    if any(error["type"] == "json_invalid" for error in errors):
        return error_response(request.scope, 400, *HTTP_ERRORS[400])

    # Unknown field names and nested paths may contain client-submitted values.
    locations = set()
    for error in errors:
        location = error.get("loc", ())
        field = location[1] if len(location) > 1 and location[0] == "body" else None
        locations.add(("body", field) if field in FEATURES else ("body",))
    return error_response(
        request.scope, 422, "invalid_transaction", "The transaction does not match the request schema.",
        fields=sorted(locations),
    )


async def handle_http_error(request: Request, exc: HTTPException):
    if exc.status_code == 500:
        return internal_error(request.scope)
    code, message = HTTP_ERRORS.get(exc.status_code, ("http_error", "The request could not be completed."))
    allow = (exc.headers or {}).get("Allow") if exc.status_code == 405 else None
    headers = {"Allow": allow} if allow is not None else None
    return error_response(request.scope, exc.status_code, code, message, headers=headers)
