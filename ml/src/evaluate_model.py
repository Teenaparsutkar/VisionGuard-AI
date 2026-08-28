import pandas as pd
import joblib
import numpy as np

from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# Configuration
# ============================================================

TEST_FILE = Path("ml/results/test_features.csv")

MODEL_FILE = Path("ml/models/quality_model.pkl")

ENCODER_FILE = Path("ml/models/label_encoder.pkl")

RESULTS_DIR = Path("ml/results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Feature columns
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


# ============================================================
# Main evaluation
# ============================================================

def main():

    print("=" * 60)
    print("VISIONGUARD AI - MODEL EVALUATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    print("\nLoading unseen test dataset...")

    df = pd.read_csv(TEST_FILE)

    print(f"Test samples: {len(df)}")

    X_test = df[FEATURE_COLUMNS]

    y_test = df["label"]

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading trained model...")

    model = joblib.load(MODEL_FILE)

    label_encoder = joblib.load(ENCODER_FILE)

    # --------------------------------------------------------
    # Encode test labels
    # --------------------------------------------------------

    y_test_encoded = label_encoder.transform(y_test)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test_encoded,
        predictions
    )

    print("\n" + "=" * 60)

    print(
        f"TEST ACCURACY: "
        f"{accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT")
    print("=" * 60)

    report = classification_report(
        y_test_encoded,
        predictions,
        target_names=label_encoder.classes_,
        digits=4
    )

    print(report)

    # Save report
    report_file = RESULTS_DIR / "classification_report.txt"

    with open(report_file, "w") as file:
        file.write(report)

        file.write(
            f"\nTest Accuracy: "
            f"{accuracy:.4f}\n"
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print("Generating confusion matrix...")

    cm = confusion_matrix(
        y_test_encoded,
        predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        ax=ax,
        xticks_rotation=45
    )

    plt.title(
        "VisionGuard AI - Confusion Matrix"
    )

    plt.tight_layout()

    confusion_file = (
        RESULTS_DIR /
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_file,
        dpi=200
    )

    plt.close()

    print(
        f"Confusion matrix saved to:\n"
        f"{confusion_file}"
    )

    # --------------------------------------------------------
    # Per-class accuracy
    # --------------------------------------------------------

    print("\nPER-CLASS ACCURACY")
    print("=" * 60)

    for index, class_name in enumerate(
        label_encoder.classes_
    ):

        total = cm[index].sum()

        correct = cm[index, index]

        class_accuracy = (
            correct / total
            if total > 0
            else 0
        )

        print(
            f"{class_name:22s}: "
            f"{class_accuracy * 100:.2f}%"
        )

    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()