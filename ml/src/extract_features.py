import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/degraded")
OUTPUT_DIR = Path("ml/results")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# Feature extraction
# ============================================================

def extract_features(image_path):
    """
    Extract image-quality related features from an image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # Convert images
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --------------------------------------------------------
    # 1. Brightness
    # --------------------------------------------------------

    brightness = float(np.mean(gray))

    # --------------------------------------------------------
    # 2. Contrast
    # --------------------------------------------------------

    contrast = float(np.std(gray))

    # --------------------------------------------------------
    # 3. Sharpness
    # --------------------------------------------------------

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    sharpness = float(laplacian.var())

    # --------------------------------------------------------
    # 4. Noise estimation
    # --------------------------------------------------------

    # High-frequency component
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    noise_residual = gray.astype(np.float32) - blurred.astype(np.float32)

    noise = float(np.std(noise_residual))

    # --------------------------------------------------------
    # 5. Entropy
    # --------------------------------------------------------

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    histogram = histogram / np.sum(histogram)

    entropy = float(
        -np.sum(
            histogram[histogram > 0]
            * np.log2(histogram[histogram > 0])
        )
    )

    # --------------------------------------------------------
    # 6. Saturation
    # --------------------------------------------------------

    saturation = float(np.mean(hsv[:, :, 1]))

    # --------------------------------------------------------
    # 7. Edge density
    # --------------------------------------------------------

    edges = cv2.Canny(gray, 100, 200)

    edge_density = float(np.mean(edges > 0))

    # --------------------------------------------------------
    # Exposure statistics
    # --------------------------------------------------------

    dark_pixel_ratio = float(np.mean(gray < 30))

    bright_pixel_ratio = float(np.mean(gray > 225))

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "noise": noise,
        "entropy": entropy,
        "saturation": saturation,
        "edge_density": edge_density,
        "dark_pixel_ratio": dark_pixel_ratio,
        "bright_pixel_ratio": bright_pixel_ratio,
    }


# ============================================================
# Process dataset
# ============================================================

def process_dataset(split):

    split_dir = DATA_DIR / split

    rows = []

    class_directories = [
        directory
        for directory in split_dir.iterdir()
        if directory.is_dir()
    ]

    print(f"\nProcessing {split} dataset...")
    print(f"Classes found: {len(class_directories)}")

    for class_dir in sorted(class_directories):

        label = class_dir.name

        image_files = [
            file
            for file in class_dir.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(
            f"{label}: "
            f"{len(image_files)} images"
        )

        for image_file in image_files:

            features = extract_features(image_file)

            if features is None:
                print(
                    f"Warning: could not read "
                    f"{image_file}"
                )
                continue

            features["label"] = label
            features["filename"] = image_file.name

            rows.append(features)

    dataframe = pd.DataFrame(rows)

    output_file = OUTPUT_DIR / f"{split}_features.csv"

    dataframe.to_csv(output_file, index=False)

    print(
        f"\nSaved {len(dataframe)} records to:"
        f"\n{output_file}"
    )

    return dataframe


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("VISIONGUARD AI - FEATURE EXTRACTION")
    print("=" * 60)

    train_df = process_dataset("train")

    test_df = process_dataset("test")

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 60)

    print("\nTraining shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    print("\nFeature columns:")

    feature_columns = [
        column
        for column in train_df.columns
        if column not in ["label", "filename"]
    ]

    for feature in feature_columns:
        print(f"  - {feature}")


if __name__ == "__main__":
    main()