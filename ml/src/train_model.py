import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score


# ============================================================
# Configuration
# ============================================================

TRAIN_FILE = Path("ml/results/train_features.csv")
MODEL_DIR = Path("ml/models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "quality_model.pkl"
ENCODER_FILE = MODEL_DIR / "label_encoder.pkl"


# ============================================================
# Load dataset
# ============================================================

print("=" * 60)
print("VISIONGUARD AI - MODEL TRAINING")
print("=" * 60)

print("\nLoading training dataset...")

df = pd.read_csv(TRAIN_FILE)

print(f"Training samples: {len(df)}")


# ============================================================
# Prepare features and labels
# ============================================================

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

X = df[FEATURE_COLUMNS]

y = df["label"]


# ============================================================
# Encode labels
# ============================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nClasses:")

for index, class_name in enumerate(label_encoder.classes_):
    print(f"  {index}: {class_name}")


# ============================================================
# Train Random Forest
# ============================================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

model.fit(X, y_encoded)


# ============================================================
# Training evaluation
# ============================================================

train_predictions = model.predict(X)

train_accuracy = accuracy_score(
    y_encoded,
    train_predictions
)

print(
    f"\nTraining Accuracy: "
    f"{train_accuracy:.4f}"
)


# ============================================================
# Feature importance
# ============================================================

print("\nFeature Importance:")

importance = model.feature_importances_

feature_importance = sorted(
    zip(FEATURE_COLUMNS, importance),
    key=lambda x: x[1],
    reverse=True
)

for feature, value in feature_importance:
    print(
        f"  {feature:22s}: "
        f"{value:.4f}"
    )


# ============================================================
# Save model
# ============================================================

joblib.dump(model, MODEL_FILE)

joblib.dump(
    label_encoder,
    ENCODER_FILE
)

print("\nModel saved to:")
print(MODEL_FILE)

print("\nLabel encoder saved to:")
print(ENCODER_FILE)

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)