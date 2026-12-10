import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]

GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

# Select sample images
genuine_path = GENUINE_DIR / "original_1_1.png"
forged_path = FORGED_DIR / "forgeries_1_1.png"


def preprocess_preview(image_path):

    # Load grayscale image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(image_path)

    # Gaussian noise reduction
    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    # Otsu thresholding
    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Adaptive thresholding
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10
    )

    return image, blurred, otsu, adaptive


# Process samples
samples = [
    ("Genuine", genuine_path),
    ("Forged", forged_path)
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for row, (label, path) in enumerate(samples):

    original, blurred, otsu, adaptive = preprocess_preview(path)

    images = [
        original,
        blurred,
        otsu,
        adaptive
    ]

    titles = [
        f"{label} - Original",
        "Gaussian Blur",
        "Otsu Threshold",
        "Adaptive Threshold"
    ]

    for col in range(4):

        axes[row, col].imshow(images[col], cmap="gray")
        axes[row, col].set_title(titles[col])
        axes[row, col].axis("off")

plt.tight_layout()

output = ROOT / "reports/graphs/preprocessing_comparison.png"

plt.savefig(output, dpi=300, bbox_inches="tight")

plt.show()

print("Preprocessing comparison completed!")
print("Saved at:", output)