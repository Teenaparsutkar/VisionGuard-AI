import cv2
import numpy as np
from pathlib import Path
import random
import shutil

# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42
TOTAL_IMAGES = 1000
TRAIN_RATIO = 0.80

SOURCE_DIR = Path("data/raw/101_ObjectCategories")
OUTPUT_DIR = Path("data/degraded")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# Get image files
# ============================================================

def get_image_files():
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    files = []

    for category in SOURCE_DIR.iterdir():
        if category.is_dir():
            for image_file in category.iterdir():
                if image_file.suffix.lower() in image_extensions:
                    files.append(image_file)

    return files


# ============================================================
# Image degradation functions
# ============================================================

def add_blur(image):
    return cv2.GaussianBlur(image, (15, 15), 0)


def underexpose(image):
    return cv2.convertScaleAbs(image, alpha=0.45, beta=0)


def overexpose(image):
    return cv2.convertScaleAbs(image, alpha=1.8, beta=20)


def add_noise(image):
    noise = np.random.normal(0, 25, image.shape).astype(np.float32)

    noisy = image.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)


def severe_degradation(image):
    degraded = cv2.GaussianBlur(image, (17, 17), 0)

    noise = np.random.normal(0, 35, degraded.shape).astype(np.float32)

    degraded = degraded.astype(np.float32) + noise
    degraded = np.clip(degraded, 0, 255)

    degraded = cv2.convertScaleAbs(
        degraded.astype(np.uint8),
        alpha=0.6,
        beta=0
    )

    return degraded


def add_visual_defect(image):
    """
    Creates a synthetic localized defect by adding
    a rectangular damaged region.
    """

    result = image.copy()

    height, width = result.shape[:2]

    defect_width = max(10, width // 5)
    defect_height = max(10, height // 5)

    x = random.randint(0, max(0, width - defect_width))
    y = random.randint(0, max(0, height - defect_height))

    # Add a visible damaged region
    cv2.rectangle(
        result,
        (x, y),
        (x + defect_width, y + defect_height),
        (0, 0, 0),
        -1
    )

    return result


# ============================================================
# Save helper
# ============================================================

def save_image(image, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


# ============================================================
# Main dataset generation
# ============================================================

def main():

    print("Collecting images...")

    all_images = get_image_files()

    print(f"Total source images found: {len(all_images)}")

    if len(all_images) < TOTAL_IMAGES:
        raise ValueError(
            f"Only {len(all_images)} images found. "
            f"Need at least {TOTAL_IMAGES}."
        )

    # Randomly select source images
    random.shuffle(all_images)

    selected_images = all_images[:TOTAL_IMAGES]

    train_count = int(TOTAL_IMAGES * TRAIN_RATIO)

    train_images = selected_images[:train_count]
    test_images = selected_images[train_count:]

    print(f"Training source images: {len(train_images)}")
    print(f"Testing source images: {len(test_images)}")

    # Clean old generated dataset
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    # Quality conditions
    degradations = {
        "clean": lambda img: img,
        "blur": add_blur,
        "underexposure": underexpose,
        "overexposure": overexpose,
        "noise": add_noise,
        "severe_degradation": severe_degradation,
        "defect": add_visual_defect
    }

    # Generate training and testing data
    for split_name, images in [
        ("train", train_images),
        ("test", test_images)
    ]:

        print(f"\nGenerating {split_name} dataset...")

        for index, image_path in enumerate(images):

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            # Resize for consistency
            image = cv2.resize(image, (224, 224))

            base_name = f"{index:05d}"

            for label, degradation_function in degradations.items():

                degraded = degradation_function(image)

                output_path = (
                    OUTPUT_DIR
                    / split_name
                    / label
                    / f"{base_name}.jpg"
                )

                save_image(degraded, output_path)

            if (index + 1) % 100 == 0:
                print(
                    f"{split_name}: "
                    f"{index + 1}/{len(images)} images processed"
                )

    print("\n====================================")
    print("Dataset generation completed!")
    print("====================================")

    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()