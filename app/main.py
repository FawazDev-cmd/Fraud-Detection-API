from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status

from app.api.routes import router
from app.core.config import load_fraud_threshold
from app.ml.model_loader import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    threshold = load_fraud_threshold()
    model = load_model()
    app.state.fraud_threshold = threshold
    app.state.model = model
    try:
        yield
    finally:
        app.state.model = None
        app.state.fraud_threshold = None


app = FastAPI(lifespan=lifespan)


@app.get("/health", responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Model not ready"}})
def health_check(request: Request, response: Response):
    model_loaded = getattr(request.app.state, "model", None) is not None
    if not model_loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "healthy" if model_loaded else "unhealthy", "model_loaded": model_loaded}


app.include_router(router)
