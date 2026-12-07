"""Unit tests of the logic (mylib/classifier.py)"""

from pathlib import Path

import pytest
from PIL import Image

from mylib import classifier

IMAGE_PATH = Path(__file__).parent.parent / "images" / "dog.png"


@pytest.fixture
def image():
    """Open the test image"""
    return Image.open(IMAGE_PATH)


def test_predict(image):
    """Check that the prediction is one of the class names"""
    assert classifier.predict(image) in classifier.CLASS_NAMES


def test_predict_not_an_image():
    """Check that predict refuses an input that is not an image"""
    with pytest.raises(TypeError):
        classifier.predict("dog.png")


def test_resize(image):
    """Check that the image has the new size"""
    resized_image = classifier.resize(image, 60, 40)
    assert resized_image.size == (60, 40)


@pytest.mark.parametrize("width, height", [(0, 40), (60, -5)])
def test_resize_wrong_size(image, width, height):
    """Check that resize refuses a width or a height that is not positive"""
    with pytest.raises(ValueError):
        classifier.resize(image, width, height)
