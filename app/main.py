import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from app.api.errors import handle_http_error, handle_validation_error
from app.api.routes import router
from app.core.config import load_fraud_threshold
from app.core.operational_logging import RequestLoggingMiddleware, log_event
from app.ml.model_loader import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_event("startup_started")
    stage = "configuration"
    try:
        threshold = load_fraud_threshold()
        stage = "model_load"
        model = load_model()
    except Exception:
        log_event("startup_failed", logging.ERROR, error_category=stage)
        # Uvicorn logs lifespan exceptions. Strip the cause before it crosses that boundary.
        raise RuntimeError(f"Application startup failed ({stage})") from None
    app.state.fraud_threshold = threshold
    app.state.model = model
    log_event("model_ready")
    try:
        yield
    finally:
        app.state.model = None
        app.state.fraud_threshold = None
        log_event("shutdown_completed")


app = FastAPI(lifespan=lifespan)
app.add_exception_handler(RequestValidationError, handle_validation_error)
app.add_exception_handler(HTTPException, handle_http_error)
app.add_middleware(RequestLoggingMiddleware)


@app.get("/health", responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Model not ready"}})
def health_check(request: Request, response: Response):
    model_loaded = getattr(request.app.state, "model", None) is not None
    if not model_loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "healthy" if model_loaded else "unhealthy", "model_loaded": model_loaded}


app.include_router(router)
