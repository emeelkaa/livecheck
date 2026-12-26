"""LiveCheck HTTP API (FastAPI): quality gate, liveness, face match and the full verification decision.

Run locally:  uvicorn service.main:app --port 8000   (models in ./models, or set LIVECHECK_MODELS_DIR)
"""

import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from livecheck import config
from livecheck.pipeline import Pipeline, elapsed_ms, load_pipeline
from livecheck.quality import decode_image
from service.schemas import (
    HealthResponse,
    LivenessResponse,
    MatchResponse,
    QualityResponse,
    VerifyResponse,
)

API_VERSION = version("livecheck")
ImageFile = Annotated[UploadFile, File(description="JPEG or PNG image, at most 5 MB")]


def read_image(upload: UploadFile) -> np.ndarray:
    """Check an uploaded file's type and size, and decode it into a BGR image."""
    if upload.content_type not in config.ALLOWED_CONTENT_TYPES:
        allowed = ", ".join(config.ALLOWED_CONTENT_TYPES)
        raise HTTPException(415, f"'{upload.filename}': unsupported type {upload.content_type}; use {allowed}")
    data = upload.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"'{upload.filename}': larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        return decode_image(data)
    except ValueError as error:
        raise HTTPException(422, f"'{upload.filename}': not a readable JPEG or PNG image") from error


def default_pipeline() -> Pipeline:
    """Load the real ONNX models from LIVECHECK_MODELS_DIR (default: ./models)."""
    return load_pipeline(Path(os.environ.get(config.MODELS_DIR_ENV, config.DEFAULT_MODELS_DIR)))


def create_app(pipeline_factory: Callable[[], Pipeline] = default_pipeline) -> FastAPI:
    """Build the API; the models are loaded once at startup (tests pass a factory with fake models)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = pipeline_factory()
        yield

    app = FastAPI(
        title="LiveCheck",
        version=API_VERSION,
        description="Face quality gate, liveness (anti-spoofing) and face matching for KYC-style selfie checks.",
        lifespan=lifespan,
    )

    def pipeline_of(request: Request) -> Pipeline:
        return request.app.state.pipeline

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=API_VERSION, liveness_model=config.LIVENESS_MODEL)

    @app.post("/quality", response_model=QualityResponse)
    def quality(request: Request, file: ImageFile) -> QualityResponse:
        image = read_image(file)
        started = time.perf_counter()
        report = pipeline_of(request).quality(image)
        return QualityResponse(**asdict(report), timings_ms={"quality": elapsed_ms(started)})

    @app.post("/liveness", response_model=LivenessResponse)
    def liveness(request: Request, file: ImageFile) -> LivenessResponse:
        image = read_image(file)
        pipeline = pipeline_of(request)
        started = time.perf_counter()
        face_box = pipeline.largest_face(image)
        if face_box is None:
            raise HTTPException(422, "No face found in the image")
        result = pipeline.liveness(image, face_box)
        return LivenessResponse(**asdict(result), face_box=list(face_box), timings_ms={"liveness": elapsed_ms(started)})

    @app.post("/match", response_model=MatchResponse)
    def match(request: Request, selfie: ImageFile, reference: ImageFile) -> MatchResponse:
        selfie_image, reference_image = read_image(selfie), read_image(reference)
        started = time.perf_counter()
        result = pipeline_of(request).match(selfie_image, reference_image)
        if result is None:
            raise HTTPException(422, "No face found in the selfie or the reference photo")
        return MatchResponse(**asdict(result), timings_ms={"match": elapsed_ms(started)})

    @app.post("/verify", response_model=VerifyResponse)
    def verify(
        request: Request,
        file: ImageFile,
        reference: Annotated[UploadFile | None, File(description="Optional reference photo (e.g. from an ID)")] = None,
    ) -> VerifyResponse:
        selfie_image = read_image(file)
        reference_image = read_image(reference) if reference is not None else None
        result = pipeline_of(request).verify(selfie_image, reference_image)
        return VerifyResponse(**asdict(result))

    return app


app = create_app()
