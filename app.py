import base64
import binascii
import os
import subprocess
import tempfile

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS, cross_origin

from cnnClassifier.pipeline.predict import ModelUnavailableError, PredictionPipeline

app = Flask(__name__)
CORS(app)

# Retraining from the web app is off unless explicitly enabled, because it runs the full DVC pipeline
ENABLE_TRAIN_ROUTE = os.environ.get("ENABLE_TRAIN_ROUTE") == "1"


@app.route("/", methods=["GET"])
@cross_origin()
def home():
    return render_template("index.html")


@app.route("/train", methods=["POST"])
@cross_origin()
def train_route():
    if not ENABLE_TRAIN_ROUTE:
        return jsonify({"error": "Training is disabled. Set ENABLE_TRAIN_ROUTE=1 to enable it."}), 403
    result = subprocess.run(["dvc", "repro"], capture_output=True, text=True)
    if result.returncode != 0:
        return jsonify({"error": "dvc repro failed", "log": result.stderr[-2000:]}), 500
    return jsonify({"status": "Training completed"})


@app.route("/predict", methods=["POST"])
@cross_origin()
def predict_route():
    payload = request.get_json(silent=True) or {}
    try:
        image_bytes = base64.b64decode(payload["image"], validate=True)
    except (KeyError, TypeError, binascii.Error):
        return jsonify({"error": "Send JSON with a base64-encoded image in the 'image' field."}), 400

    # Write each upload to its own temporary file so concurrent requests do not overwrite each other
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
        handle.write(image_bytes)
        path = handle.name
    try:
        return jsonify(PredictionPipeline(path).predict())
    except ModelUnavailableError as error:
        app.logger.error("%s", error)
        return jsonify({"error": "The model is not available on the server."}), 503
    except OSError:
        return jsonify({"error": "The uploaded data is not a readable image."}), 400
    finally:
        os.remove(path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
