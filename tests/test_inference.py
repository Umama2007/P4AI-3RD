"""Step 9: Unit and API integration tests for inference output and upload validation."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import PROTOTYPE_DISCLAIMER, RoadDamagePredictor
from app.main import create_app
from src.models import SmallCNN


@pytest.fixture()
def dummy_predictor() -> RoadDamagePredictor:
    model = SmallCNN(channels=[32, 64, 128, 128], num_classes=2)
    return RoadDamagePredictor(model=model, image_size=128)


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (200, 200)) -> bytes:
    arr = np.random.randint(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def test_predictor_probabilities_sum_to_one_and_valid_label(
    dummy_predictor: RoadDamagePredictor,
) -> None:
    jpg_bytes = _make_image_bytes("JPEG")
    out = dummy_predictor.predict_bytes(jpg_bytes)

    assert out["label"] in {"damaged", "undamaged"}
    assert 0.0 <= out["confidence"] <= 1.0
    probs = out["probabilities"]
    assert pytest.approx(probs["damaged"] + probs["undamaged"], abs=1e-4) == 1.0
    assert out["confidence"] == pytest.approx(probs[out["label"]], abs=1e-5)
    assert out["disclaimer"] == PROTOTYPE_DISCLAIMER


def test_fastapi_ui_displays_exact_disclaimer(dummy_predictor: RoadDamagePredictor) -> None:
    test_app = create_app(predictor=dummy_predictor)
    with TestClient(test_app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert PROTOTYPE_DISCLAIMER in resp.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True


@pytest.mark.parametrize(
    ("filename", "fmt", "mime"),
    [
        ("road.jpg", "JPEG", "image/jpeg"),
        ("pothole.png", "PNG", "image/png"),
    ],
)
def test_fastapi_predict_valid_jpg_and_png(
    dummy_predictor: RoadDamagePredictor,
    filename: str,
    fmt: str,
    mime: str,
) -> None:
    test_app = create_app(predictor=dummy_predictor)
    payload = _make_image_bytes(fmt)
    with TestClient(test_app) as client:
        resp = client.post("/predict", files={"file": (filename, payload, mime)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] in {"damaged", "undamaged"}
        assert pytest.approx(
            body["probabilities"]["damaged"] + body["probabilities"]["undamaged"], abs=1e-4
        ) == 1.0
        assert body["disclaimer"] == PROTOTYPE_DISCLAIMER


def test_fastapi_rejects_invalid_extension_and_corrupt_bytes(
    dummy_predictor: RoadDamagePredictor,
) -> None:
    test_app = create_app(predictor=dummy_predictor)
    with TestClient(test_app) as client:
        bad_ext = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert bad_ext.status_code == 400
        assert "Only JPG and PNG" in bad_ext.json()["detail"]

        corrupt = client.post(
            "/predict", files={"file": ("broken.jpg", b"not_a_jpeg_stream", "image/jpeg")}
        )
        assert corrupt.status_code == 400
        assert "valid JPEG or PNG" in corrupt.json()["detail"]


def test_fastapi_rejects_oversized_upload(dummy_predictor: RoadDamagePredictor) -> None:
    test_app = create_app(predictor=dummy_predictor)
    oversized = b"\xff" * (10 * 1024 * 1024 + 512)
    with TestClient(test_app) as client:
        resp = client.post("/predict", files={"file": ("huge.jpg", oversized, "image/jpeg")})
        assert resp.status_code == 413


def test_fastapi_rejects_empty_file_and_bad_mime(dummy_predictor: RoadDamagePredictor) -> None:
    test_app = create_app(predictor=dummy_predictor)
    with TestClient(test_app) as client:
        empty_resp = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert empty_resp.status_code == 400
        assert "empty" in empty_resp.json()["detail"].lower()

        bad_mime = client.post("/predict", files={"file": ("fake.jpg", b"abc", "text/html")})
        assert bad_mime.status_code == 400
        assert "MIME" in bad_mime.json()["detail"]


def test_fastapi_returns_503_when_model_unloaded(dummy_predictor: RoadDamagePredictor) -> None:
    test_app = create_app(predictor=dummy_predictor)
    payload = _make_image_bytes("JPEG")
    with TestClient(test_app) as client:
        client.app.state.predictor = None  # type: ignore[attr-defined]
        resp = client.post("/predict", files={"file": ("road.jpg", payload, "image/jpeg")})
        assert resp.status_code == 503

