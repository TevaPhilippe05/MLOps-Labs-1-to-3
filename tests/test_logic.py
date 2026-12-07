"""Unit tests of the logic (mylib/classifier.py)"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mylib import classifier

IMAGE_PATH = Path(__file__).parent.parent / "images" / "dog.png"


@pytest.fixture
def image():
    """Open the test image"""
    return Image.open(IMAGE_PATH)


@pytest.fixture
def model():
    """Load the ONNX model"""
    return classifier.Classifier()


def test_model_files_exist():
    """Check that the exported model and its class names are in the project"""
    assert classifier.MODEL_PATH.exists()
    assert classifier.CLASS_NAMES_PATH.exists()
    assert classifier.METADATA_PATH.exists()


def test_preprocess(model, image):
    """Check that the image has the shape and the values expected by the model"""
    array = model.preprocess(image)
    assert array.shape == (1, 3, 224, 224)
    assert array.dtype == np.float32
    assert array.min() >= 0
    assert array.max() <= 1


def test_predict(model, image):
    """Check that the prediction is one of the class names"""
    assert model.predict(image) in model.class_names


def test_predict_not_an_image(model):
    """Check that predict refuses an input that is not an image"""
    with pytest.raises(TypeError):
        model.predict("dog.png")


def test_resize(image):
    """Check that the image has the new size"""
    resized_image = classifier.resize(image, 60, 40)
    assert resized_image.size == (60, 40)


@pytest.mark.parametrize("width, height", [(0, 40), (60, -5)])
def test_resize_wrong_size(image, width, height):
    """Check that resize refuses a width or a height that is not positive"""
    with pytest.raises(ValueError):
        classifier.resize(image, width, height)
