"""Logic of the project: prediction of the class of an image and resizing"""

import random

from PIL import Image

CLASS_NAMES = [
    "Abyssinian",
    "American Bulldog",
    "American Pit Bull Terrier",
    "Basset Hound",
    "Beagle",
    "Bengal",
    "Birman",
    "Bombay",
    "Boxer",
    "British Shorthair",
    "Chihuahua",
    "Egyptian Mau",
    "English Cocker Spaniel",
    "English Setter",
    "German Shorthaired",
    "Great Pyrenees",
    "Havanese",
    "Japanese Chin",
    "Keeshond",
    "Leonberger",
    "Maine Coon",
    "Miniature Pinscher",
    "Newfoundland",
    "Persian",
    "Pomeranian",
    "Pug",
    "Ragdoll",
    "Russian Blue",
    "Saint Bernard",
    "Samoyed",
    "Scottish Terrier",
    "Shiba Inu",
    "Siamese",
    "Sphynx",
    "Staffordshire Bull Terrier",
    "Wheaten Terrier",
    "Yorkshire Terrier",
]


def predict(image):
    """Return a random class name for the image"""
    if not isinstance(image, Image.Image):
        raise TypeError("The input must be a PIL image")
    return random.choice(CLASS_NAMES)


def resize(image, width, height):
    """Resize the image to the size width x height"""
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    return image.resize((width, height))
