import os
import sys

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = os.path.join("artifacts", "training", "model.h5")
# flow_from_directory assigns class indices in alphabetical folder order
CLASS_NAMES = ["Coccidiosis", "Healthy"]
IMAGE_SIZE = (224, 224)

_model = None


class ModelUnavailableError(RuntimeError):
    pass


def get_model():
    # Load the trained model once per process instead of on every request
    global _model
    if _model is None:
        if not os.path.isfile(MODEL_PATH):
            raise ModelUnavailableError(f"Trained model not found at {MODEL_PATH}")
        try:
            _model = load_model(MODEL_PATH)
        except (OSError, ValueError) as error:
            raise ModelUnavailableError(f"Could not load the trained model at {MODEL_PATH}: {error}") from error
    return _model


def preprocess(path):
    # Match training: RGB, 224x224 bilinear resize, pixel values scaled to [0, 1]
    img = image.load_img(path, target_size=IMAGE_SIZE, interpolation="bilinear")
    return np.expand_dims(image.img_to_array(img) / 255.0, axis=0)


class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename

    def predict(self):
        model = get_model()
        probabilities = model.predict(preprocess(self.filename), verbose=0)[0]
        index = int(np.argmax(probabilities))
        return [{"image": CLASS_NAMES[index], "confidence": round(float(probabilities[index]), 4)}]


if __name__ == "__main__":
    # Usage: python src/cnnClassifier/pipeline/predict.py path/to/image.jpg
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/cnnClassifier/pipeline/predict.py path/to/image.jpg")
    print(PredictionPipeline(sys.argv[1]).predict()[0])
