import cv2
import numpy as np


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


def extract_features_from_image(image):
    """Extract the same quality features used during training."""

    if image is None:
        raise ValueError("Invalid image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Brightness
    brightness = float(np.mean(gray))

    # Contrast
    contrast = float(np.std(gray))

    # Sharpness
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(laplacian.var())

    # Noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    noise_residual = (
        gray.astype(np.float32)
        - blurred.astype(np.float32)
    )

    noise = float(np.std(noise_residual))

    # Entropy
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

    # Saturation
    saturation = float(np.mean(hsv[:, :, 1]))

    # Edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.mean(edges > 0))

    # Exposure statistics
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