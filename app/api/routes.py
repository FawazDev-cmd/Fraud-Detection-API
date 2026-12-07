import re

from fastapi import APIRouter, HTTPException, Request
from fastapi.routing import APIRoute

from app.api.errors import ErrorResponse
from app.api.schemas import FEATURES, PredictionResponse, TransactionRequest
from app.ml.model_contract import InputNumericalOverflow
from app.services.prediction_service import predict_transaction


# HTTP media type tokens and quoted parameter values.
_TOKEN = r"[!#$%&'*+.^_`|~0-9A-Za-z-]++"
_QUOTED_STRING = r'"(?:[\t\x20-\x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t\x20-\x7e\x80-\xff])*+"'
_MEDIA_TYPE = re.compile(
    rf"(?P<type>{_TOKEN})/(?P<subtype>{_TOKEN})"
    rf"(?:[ \t]*+;[ \t]*+(?:{_TOKEN}=(?:{_TOKEN}|{_QUOTED_STRING}))?)*"
)


def _is_json_media_type(value):
    match = _MEDIA_TYPE.fullmatch(value.strip(" \t"))
    if match is None or match["type"].lower() != "application":
        return False
    subtype = match["subtype"].lower()
    return subtype == "json" or (len(subtype) > 5 and subtype.endswith("+json"))


class PredictionRoute(APIRoute):
    def get_route_handler(self):
        predict_request = super().get_route_handler()

        async def handle_prediction(request: Request):
            if getattr(request.app.state, "model", None) is None:
                raise HTTPException(status_code=503)

            if await request.body() and not _is_json_media_type(request.headers.get("content-type", "")):
                raise HTTPException(status_code=415)
            return await predict_request(request)

        return handle_prediction


router = APIRouter(route_class=PredictionRoute)

@router.post("/predict", response_model=PredictionResponse, responses={
    400: {"model": ErrorResponse, "description": "Malformed JSON or invalid encoding"},
    415: {"model": ErrorResponse, "description": "Unsupported media type"},
    422: {"model": ErrorResponse, "description": "Invalid transaction or numerical overflow"},
    500: {"model": ErrorResponse, "description": "Internal inference error"},
    503: {"model": ErrorResponse, "description": "Model not ready"},
})
def predict(payload: TransactionRequest, request: Request):
    features = [getattr(payload, name) for name in FEATURES]
    try:
        return predict_transaction(request.app.state.model, features, request.app.state.fraud_threshold)
    except InputNumericalOverflow:
        raise HTTPException(status_code=422) from None
