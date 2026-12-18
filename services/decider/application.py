"""FastAPI app exposing a System One-compatible API (POST /v1/systemone)."""

import json
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from decider import __version__
from decider.api import RequestError, answer
from decider.model import load_model, loaded

API_KEY = os.environ.get("DECIDER_API_KEY")
TEMPERATURE = float(os.environ.get("DECIDER_TEMPERATURE", "1.0"))
MAX_BODY_BYTES = int(os.environ.get("DECIDER_MAX_BODY_BYTES", str(1024 * 1024)))

app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)


def _json(status: int, payload: dict, request_id: str) -> JSONResponse:
    return JSONResponse(payload, status_code=status, headers={"x-typesafe-request-id": request_id})


def _authorized(request: Request) -> bool:
    return not API_KEY or request.headers.get("authorization") == f"Bearer {API_KEY}"


@app.get("/healthz")
async def healthz():
    # Does not load the model, so it stays fast on a fresh fiber.
    return {"ok": True, "version": __version__, "model_loaded": loaded()}


@app.get("/v1/models")
async def models(request: Request):
    request_id = str(uuid.uuid4())
    if not _authorized(request):
        return _json(401, {"error": "missing or invalid bearer key"}, request_id)
    started = time.perf_counter()
    model = load_model()
    return _json(200, {
        "data": [{
            "name": model.name,
            "description": "NLI zero-shot cross-encoder serving the System One API on CPU (lampyr-decider)",
            "release_date": None,
            "backend": "onnxruntime-cpu",
            "labels": model.labels,
            "max_length": model.max_length,
            "temperature": TEMPERATURE,
            "source": model.manifest,
            "load_ms": round((time.perf_counter() - started) * 1000, 1),
        }]
    }, request_id)


@app.post("/v1/systemone")
async def systemone(request: Request):
    # async def on purpose: inference runs inline on the event loop rather than in a worker
    # thread, keeping the guest single-threaded. One fiber serves one request at a time anyway.
    request_id = str(uuid.uuid4())
    if not _authorized(request):
        return _json(401, {"error": "missing or invalid bearer key"}, request_id)
    raw = await request.body()
    if MAX_BODY_BYTES and len(raw) > MAX_BODY_BYTES:
        return _json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"}, request_id)
    try:
        body = json.loads(raw)
    except ValueError as error:
        return _json(422, {"error": f"invalid JSON: {error}"}, request_id)
    try:
        return _json(200, answer(load_model(), body, TEMPERATURE), request_id)
    except RequestError as error:
        return _json(422, {"error": str(error)}, request_id)


@app.get("/")
async def index():
    return {
        "service": "lampyr-decider",
        "version": __version__,
        "endpoints": ["POST /v1/systemone", "GET /v1/models", "GET /healthz"],
    }
