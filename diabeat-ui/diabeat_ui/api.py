from __future__ import annotations

import json
import time
import uuid
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from diabeat_ui.audit import AuditLogger
from diabeat_ui.config import DEMO_API_KEY, PREDICT_AUDIT_LOG_PATH, RESOURCES_DIR, STATIC_DIR
from diabeat_ui.schemas import PatientInferenceInput, PredictionResponse
from diabeat_ui.service import InferenceService

app = FastAPI(title="dIAbeat-AI UI", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/resources", StaticFiles(directory=RESOURCES_DIR), name="resources")


# Reuse a single inference service instance for the whole app.
@lru_cache(maxsize=1)
def get_service() -> InferenceService:
    return InferenceService()


# Reuse a single audit logger writing to the JSONL trail.
@lru_cache(maxsize=1)
def get_audit_logger() -> AuditLogger:
    return AuditLogger(PREDICT_AUDIT_LOG_PATH)


# Reject inference calls when the demo API key is missing or invalid.
def require_api_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != DEMO_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )


# Attach a request id and timer to every incoming HTTP request.
@app.middleware("http")
async def attach_request_context(request: Request, call_next) -> Response:
    request.state.request_id = str(uuid.uuid4())
    request.state.started_at = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


# Warm the heavy service dependencies during application startup.
@app.on_event("startup")
def warm_up_service() -> None:
    get_service()
    get_audit_logger()


# Serve the single-page UI from the static folder.
@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# Return validation errors while also logging the rejected payload.
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    if request.url.path == "/predict":
        log_predict_event(
            request=request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            payload=await read_request_payload(request),
            error={
                "type": "validation_error",
                "detail": exc.errors(),
            },
        )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors()},
    )


# Return HTTP errors while also logging the failed inference attempt.
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    if request.url.path == "/predict":
        log_predict_event(
            request=request,
            status_code=exc.status_code,
            payload=await read_request_payload(request),
            error={
                "type": "http_exception",
                "detail": exc.detail,
            },
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


# Return a safe 500 response while keeping an audit trace of the exception.
@app.exception_handler(Exception)
async def unexpected_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    if request.url.path == "/predict":
        log_predict_event(
            request=request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            payload=await read_request_payload(request),
            error={
                "type": exc.__class__.__name__,
                "detail": str(exc),
            },
        )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


# Run one inference call, then log its interpreted output.
@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict(
    payload: PatientInferenceInput,
    request: Request,
    service: InferenceService = Depends(get_service),
) -> PredictionResponse:
    response = service.predict(payload)
    log_predict_event(
        request=request,
        status_code=status.HTTP_200_OK,
        payload=payload.model_dump(),
        response_body=response.model_dump(),
    )
    return response


# Read and decode the raw request body for audit logging.
async def read_request_payload(request: Request) -> Any:
    body = await request.body()
    if not body:
        return None

    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {
            "raw_body": body.decode("utf-8", errors="replace"),
        }


# Persist one audit event with timing and request metadata.
def log_predict_event(
    request: Request,
    status_code: int,
    payload: Any,
    response_body: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> None:
    duration_ms = None
    started_at = getattr(request.state, "started_at", None)
    if started_at is not None:
        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)

    get_audit_logger().append(
        {
            "request_id": getattr(request.state, "request_id", None),
            "route": str(request.url.path),
            "method": request.method,
            "status_code": status_code,
            "duration_ms": duration_ms,
            "client_ip": request.client.host if request.client else None,
            "user_agent": request.headers.get("user-agent"),
            "api_key_provided": bool(request.headers.get("x-api-key")),
            "payload": payload,
            "response": response_body,
            "error": error,
        }
    )
