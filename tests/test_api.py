"""Integration tests of the API (api/api.py)"""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app

IMAGE_PATH = Path(__file__).parent.parent / "images" / "dog.png"


@pytest.fixture
def client():
    """Create the TestClient used to call the endpoints"""
    # The "with" runs the lifespan of the API, so the model is loaded
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def image_bytes():
    """Return the test image as JPEG bytes, like an uploaded file"""
    image = Image.open(IMAGE_PATH).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    # Go back to the beginning of the buffer, otherwise an empty file is sent
    buffer.seek(0)
    return buffer


def test_home(client):
    """Check that the home page is shown"""
    response = client.get("/")
    assert response.status_code == 200


def test_health(client):
    """Check that the health check answers"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "model_version" in response.json()


def test_predict(client, image_bytes):
    """Check that /predict returns one of the class names"""
    response = client.post("/predict", files={"file": image_bytes})
    assert response.status_code == 200
    assert response.json()["label"] in client.app.state.classifier.class_names


def test_predict_not_an_image(client):
    """Check that /predict refuses a file that is not an image"""
    response = client.post("/predict", files={"file": b"hello"})
    assert response.status_code == 400


def test_resize(client, image_bytes):
    """Check that /resize returns the image with the new size"""
    data = {"width": "60", "height": "40"}
    response = client.post("/resize", files={"file": image_bytes}, data=data)
    assert response.status_code == 200
    resized_image = Image.open(io.BytesIO(response.content))
    assert resized_image.size == (60, 40)


def test_resize_wrong_size(client, image_bytes):
    """Check that /resize refuses a width that is not positive"""
    data = {"width": "0", "height": "40"}
    response = client.post("/resize", files={"file": image_bytes}, data=data)
    assert response.status_code == 400
