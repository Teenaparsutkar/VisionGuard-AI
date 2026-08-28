from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("ml/models/quality_model.pkl")
ENCODER_PATH = Path("ml/models/label_encoder.pkl")


# Load the trained model once
model = joblib.load(MODEL_PATH)

label_encoder = joblib.load(ENCODER_PATH)


FEATURE_COLUMNS = [
    "brightness",
    "contrast",
    "sharpness",
    "noise",
    "entropy",
    "saturation",
    "edge_density",
    "dark_pixel_ratio",
    "bright_pixel_ratio",
]


def predict_quality(features):
    """Predict image quality and return confidence scores."""

    feature_data = pd.DataFrame([features])

    # Keep exactly the same order used during training
    feature_data = feature_data[FEATURE_COLUMNS]

    prediction = model.predict(feature_data)[0]

    probabilities = model.predict_proba(feature_data)[0]

    predicted_label = label_encoder.inverse_transform(
        [prediction]
    )[0]

    class_probabilities = {}

    for index, class_name in enumerate(label_encoder.classes_):
        class_probabilities[class_name] = float(
            probabilities[index]
        )

    confidence = float(max(probabilities))

    return {
        "label": predicted_label,
        "confidence": confidence,
        "probabilities": class_probabilities,
    }