"""
Flask web app for the Plant Disease Detection System.

Usage:
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import uuid
from flask import Flask, request, render_template, url_for

from utils.preprocess import load_trained_model, load_class_map, predict_image, format_disease_name
from utils.remedies import get_remedy

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMG_SIZE = 160
MODEL_PATH = "model/best_model.keras"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

_model = None
_class_map = None


def get_model():
    """Lazy-load the model once, on first request, instead of at import time."""
    global _model, _class_map
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at '{MODEL_PATH}'. "
                f"Run 'python train.py' first (see README.md)."
            )
        _model = load_trained_model(MODEL_PATH)
        _class_map = load_class_map()
    return _model, _class_map


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return render_template("index.html", result=None, error="Please choose an image file.")

    file = request.files["file"]
    if not allowed_file(file.filename):
        return render_template(
            "index.html", result=None,
            error="Unsupported file type. Please upload a PNG or JPG image.",
        )

    try:
        model, class_map = get_model()
    except FileNotFoundError as e:
        return render_template("index.html", result=None, error=str(e))

    # Save upload with a unique name so files don't collide
    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    top1_label, top1_conf, top_results = predict_image(
        model, class_map, filepath, img_size=IMG_SIZE, top_k=3
    )

    result = {
        "image_url": url_for("static", filename=f"uploads/{filename}"),
        "label": format_disease_name(top1_label),
        "confidence": f"{top1_conf:.2f}",
        "remedy": get_remedy(top1_label),
        "top_results": [
            {"label": format_disease_name(l), "confidence": f"{c:.2f}"}
            for l, c in top_results
        ],
    }
    return render_template("index.html", result=result, error=None)


if __name__ == "__main__":
    app.run(debug=True, port=5001)