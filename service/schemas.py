"""Request/response schemas of the LiveCheck API (Pydantic)."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    liveness_model: str


class QualityResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(description="Why the photo failed; empty when it passed")
    n_faces: int
    face_box: list[int] | None = Field(description="Largest face as [x, y, width, height] in pixels")
    face_size: int = Field(description="Shorter side of the face box, pixels")
    sharpness: float = Field(description="Variance of the Laplacian on the face region")
    brightness: float = Field(description="Mean grey level of the face region, 0-255")


class LivenessResult(BaseModel):
    spoof_probability: float = Field(ge=0, le=1)
    live_score: float = Field(ge=0, le=1, description="1 - spoof_probability")
    is_live: bool
    threshold: float = Field(description="Spoof probability at or above this is treated as a spoof")


class MatchResult(BaseModel):
    similarity: float = Field(ge=-1, le=1, description="Cosine similarity of the two face embeddings")
    is_match: bool
    threshold: float


class QualityResponse(QualityResult):
    timings_ms: dict[str, float]


class LivenessResponse(LivenessResult):
    face_box: list[int]
    timings_ms: dict[str, float]


class MatchResponse(MatchResult):
    timings_ms: dict[str, float]


class VerifyResponse(BaseModel):
    decision: Literal["accept", "reject", "retake"]
    reasons: list[str] = Field(description="Why the result is not 'accept'; empty when accepted")
    quality: QualityResult
    liveness: LivenessResult | None
    match: MatchResult | None
    timings_ms: dict[str, float]
