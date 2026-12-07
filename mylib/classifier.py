"""Logic of the project: prediction of the breed with the ONNX model and resizing"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).parent.parent / "model"
MODEL_PATH = MODEL_DIR / "model.onnx"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METADATA_PATH = MODEL_DIR / "metadata.json"


class Classifier:
    """Load the ONNX model once and use it to predict the breed of images"""

    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        options = ort.SessionOptions()
        # Number of CPUs of the service: 0 would let ONNX Runtime use all the CPUs of the host
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        with open(class_names_path, encoding="utf-8") as file:
            self.class_names = json.load(file)

    def preprocess(self, image):
        """Transform the image like during the training: RGB, 224x224, values in [0, 1]"""
        image = image.convert("RGB")
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255
        # From (height, width, channels) to (channels, height, width), like in PyTorch
        array = array.transpose(2, 0, 1)
        # Add the batch dimension: (1, 3, 224, 224)
        return array[np.newaxis]

    def predict(self, image):
        """Return the predicted breed of the image"""
        if not isinstance(image, Image.Image):
            raise TypeError("The input must be a PIL image")
        inputs = {self.input_name: self.preprocess(image)}
        outputs = self.session.run(None, inputs)
        logits = outputs[0][0]
        return self.class_names[int(np.argmax(logits))]


def resize(image, width, height):
    """Resize the image to the size width x height"""
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    return image.resize((width, height))


def load_metadata(metadata_path=METADATA_PATH):
    """Read the information about the model in production"""
    with open(metadata_path, encoding="utf-8") as file:
        return json.load(file)
