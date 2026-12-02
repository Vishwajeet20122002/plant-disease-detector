"""
Shared helpers for loading the trained model and running predictions,
used by both predict.py (CLI) and app.py (Flask web app).
"""
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = "model/best_model.keras"
CLASS_INDEX_PATH = "class_indices.json"


def load_trained_model(model_path=MODEL_PATH):
    return load_model(model_path)


def load_class_map(path=CLASS_INDEX_PATH):
    with open(path, "r") as f:
        idx_to_class = json.load(f)
    # JSON keys are strings; convert back to int
    return {int(k): v for k, v in idx_to_class.items()}


def preprocess_image(image_path_or_file, img_size=160):
    """Load and preprocess an image for MobileNetV2."""

    img = Image.open(image_path_or_file).convert("RGB")
    img = img.resize((img_size, img_size))

    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)

    arr = np.expand_dims(arr, axis=0)

    return arr


def predict_image(model, class_map, image_path_or_file, img_size=160, top_k=3):
    """Return (top1_label, top1_confidence, [(label, confidence), ...top_k])."""
    arr = preprocess_image(image_path_or_file, img_size=img_size)
    preds = model.predict(arr, verbose=0)[0]

    top_indices = preds.argsort()[-top_k:][::-1]
    top_results = [(class_map[i], float(preds[i]) * 100) for i in top_indices]

    top1_label, top1_confidence = top_results[0]
    return top1_label, top1_confidence, top_results


def format_disease_name(raw_label):
    """
    Convert a PlantVillage-style label like 'Tomato___Early_blight'
    into a human-friendly string: 'Tomato - Early blight'.
    """
    parts = raw_label.replace("___", "|").replace("__", "|").split("|")
    if len(parts) == 2:
        crop, disease = parts
        disease = disease.replace("_", " ").strip()
        crop = crop.replace("_", " ").strip()
        return f"{crop} — {disease}"
    return raw_label.replace("_", " ")
