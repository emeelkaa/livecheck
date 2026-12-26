"""Tests for livecheck.quality, with synthetic images and a fake face detector (no real faces needed)."""

import cv2
import numpy as np
import pytest

from livecheck import config
from livecheck.quality import Box, YuNetDetector, check_quality, decode_image, rescale_faces

FACE: Box = (100, 100, 200, 200)


def textured_image(mean: float = 128.0, size: int = 400) -> np.ndarray:
    """A sharp, noisy BGR test image with a given mean grey level."""
    rng = np.random.default_rng(0)
    noise = rng.normal(mean, 40, size=(size, size, 3))
    return np.clip(noise, 0, 255).astype(np.uint8)


def detector_returning(*boxes: Box):
    """A fake detector that always finds the given boxes."""
    return lambda image: list(boxes)


def test_sharp_well_lit_single_face_passes() -> None:
    report = check_quality(textured_image(), detector_returning(FACE))
    assert report.passed and report.reasons == ()
    assert report.n_faces == 1 and report.face_size == 200


def test_no_face_fails_with_reason() -> None:
    report = check_quality(textured_image(), detector_returning())
    assert not report.passed and report.reasons == ("no_face",)


def test_multiple_faces_fails_and_measures_the_largest() -> None:
    report = check_quality(textured_image(), detector_returning((0, 0, 90, 90), FACE))
    assert "multiple_faces" in report.reasons
    assert report.face_box == FACE


def test_small_face_fails() -> None:
    small = (10, 10, config.MIN_FACE_SIZE - 1, config.MIN_FACE_SIZE - 1)
    assert "face_too_small" in check_quality(textured_image(), detector_returning(small)).reasons


def test_blurred_image_fails_sharpness() -> None:
    blurred = cv2.GaussianBlur(textured_image(), (31, 31), 10)
    report = check_quality(blurred, detector_returning(FACE))
    assert "too_blurry" in report.reasons
    assert report.sharpness < check_quality(textured_image(), detector_returning(FACE)).sharpness


@pytest.mark.parametrize(("mean", "reason"), [(15.0, "too_dark"), (245.0, "too_bright")])
def test_bad_exposure_fails(mean: float, reason: str) -> None:
    image = np.full((400, 400, 3), mean, dtype=np.uint8)
    image[::2, ::2] = np.clip(mean + 10, 0, 255)  # keep some texture so only exposure is the issue
    assert reason in check_quality(image, detector_returning(FACE)).reasons


def test_decode_image_round_trip_and_rejects_garbage() -> None:
    ok, encoded = cv2.imencode(".jpg", textured_image())
    assert ok and decode_image(encoded.tobytes()).shape == (400, 400, 3)
    with pytest.raises(ValueError):
        decode_image(b"not an image")


def test_yunet_detector_reports_missing_model_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        YuNetDetector(tmp_path / "missing.onnx")


def test_rescale_faces_maps_coordinates_back_and_keeps_the_score() -> None:
    row = np.array([[10, 20, 30, 40, *range(10), 0.9]], dtype=np.float32)
    back = rescale_faces(row, scale=0.25)
    assert back[0, :4].tolist() == [40, 80, 120, 160]
    assert back[0, 4:14].tolist() == [4 * v for v in range(10)]
    assert back[0, 14] == pytest.approx(0.9)