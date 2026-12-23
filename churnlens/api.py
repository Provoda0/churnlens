"""FastAPI application: REST endpoints plus the static ChurnLens dashboard."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import SAMPLE_BATCH_PATH, WEB_DIR
from .features import parse_batch_rows
from .inference import ChurnPredictor, ModelArtifactsMissing
from .schemas import (
    BatchResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)

MAX_BATCH_ROWS = 500
MAX_UPLOAD_BYTES = 1_000_000


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.predictor = ChurnPredictor()
        app.state.load_error = None
    except ModelArtifactsMissing as exc:
        # Keep the dashboard available and surface a clear 503 from API routes.
        app.state.predictor = None
        app.state.load_error = str(exc)
    yield


app = FastAPI(
    title="ChurnLens API",
    version=__version__,
    description=(
        "Transparent customer-churn scoring with a PyTorch MLP, one-at-a-time "
        "risk explanations and batch CSV scoring."
    ),
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=800)
app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")


def get_predictor(request: Request) -> ChurnPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        detail = getattr(request.app.state, "load_error", None) or "Model is not loaded."
        raise HTTPException(status_code=503, detail=detail)
    return predictor


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(WEB_DIR / "assets" / "favicon.svg", media_type="image/svg+xml")


@app.get("/styles.css", include_in_schema=False)
def styles() -> FileResponse:
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def script() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        model_version=__version__,
    )


@app.get("/api/model-info", tags=["model"])
def model_info(request: Request) -> dict[str, Any]:
    predictor = get_predictor(request)
    return predictor.card


@app.post("/api/predict", response_model=PredictionResponse, tags=["scoring"])
def predict(payload: CustomerFeatures, request: Request) -> PredictionResponse:
    predictor = get_predictor(request)
    return predictor.predict(payload)


@app.get("/api/sample-batch", include_in_schema=False)
def sample_batch() -> FileResponse:
    return FileResponse(
        SAMPLE_BATCH_PATH,
        media_type="text/csv",
        filename="churnlens-sample-batch.csv",
    )


@app.post("/api/predict/batch", response_model=BatchResponse, tags=["scoring"])
async def predict_batch(request: Request, file: UploadFile = File(...)) -> BatchResponse:
    predictor = get_predictor(request)
    filename = file.filename or "upload.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Only .csv files are supported.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV is larger than the 1 MB upload limit.")
    if not content.strip():
        raise HTTPException(status_code=422, detail="The uploaded CSV is empty.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="The CSV must be UTF-8 encoded.",
        ) from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="The CSV needs a header row.")
    raw_rows = [row for row in reader if any((value or "").strip() for value in row.values() if isinstance(value, str))]
    if not raw_rows:
        raise HTTPException(status_code=422, detail="The CSV contains no data rows.")
    if len(raw_rows) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"The CSV has {len(raw_rows)} rows; the limit is {MAX_BATCH_ROWS} per upload.",
        )

    try:
        customers = parse_batch_rows(raw_rows)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    summary, rows = predictor.score_batch(customers)
    return BatchResponse(
        filename=filename,
        summary=summary,
        rows=rows,
        model_version=str(predictor.card.get("version", __version__)),
    )
