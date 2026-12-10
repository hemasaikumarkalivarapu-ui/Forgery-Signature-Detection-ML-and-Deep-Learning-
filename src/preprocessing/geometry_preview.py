import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from streamlit import image

# =====================================
# PROJECT CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

OUTPUT_DIR = ROOT / "reports/graphs"

TARGET_SIZE = 224
PADDING_RATIO = 0.10


# =====================================
# SIGNATURE PREPROCESSING
# =====================================

def preprocess_signature(image_path):

    # Load grayscale image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(image_path)

    # Step 1: Gaussian blur for threshold detection
    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    # Step 2: Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Step 3: Remove tiny isolated components
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    clean_mask = np.zeros_like(binary)

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 5:
            clean_mask[labels == i] = 255

    # Step 4: Find signature bounding box
    points = cv2.findNonZero(clean_mask)

    if points is None:
        raise ValueError(f"No signature detected: {image_path}")

    x, y, w, h = cv2.boundingRect(points)

    # Step 5: Calculate padding
    pad_x = int(w * PADDING_RATIO)
    pad_y = int(h * PADDING_RATIO)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)

    # Step 6: Crop original grayscale image
    cropped = image[y1:y2, x1:x2]

    # Step 7: Create square white canvas
    crop_h, crop_w = cropped.shape

    side = max(crop_h, crop_w)

    square = np.full((side, side), 255, dtype=np.uint8)

    offset_x = (side - crop_w) // 2
    offset_y = (side - crop_h) // 2

    square[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ] = cropped

    # Step 8: Resize while preserving aspect ratio
    resized = cv2.resize(
        square,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Step 9: Experimental binary representation
    binary_cropped = clean_mask[y1:y2, x1:x2]

    binary_square = np.zeros(
        (side, side),
        dtype=np.uint8
    )

    binary_square[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ] = binary_cropped

    binary_resized = cv2.resize(
        binary_square,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    # Dimension verification
    print("\nIMAGE DIMENSION VERIFICATION")
    print("Original:", image.shape)
    print("Grayscale:", resized.shape)
    print("Binary:", binary_resized.shape)

    return image, resized, binary_resized

# =====================================
# VISUALIZATION
# =====================================

samples = [
    ("Genuine", GENUINE_DIR / "original_1_1.png"),
    ("Forged", FORGED_DIR / "forgeries_1_1.png")
]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for row, (label, path) in enumerate(samples):

    original, grayscale, binary = preprocess_signature(path)

    images = [original, grayscale, binary]

    titles = [
        f"{label} - Original",
        "Cropped Grayscale 224x224",
        "Cropped Binary 224x224"
    ]

    for col, img in enumerate(images):

        axes[row, col].imshow(img, cmap="gray")
        axes[row, col].set_title(titles[col])
        axes[row, col].axis("off")

plt.tight_layout()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "geometry_comparison.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nGEOMETRY PROCESSING COMPLETED!")
print("Target dimensions:", TARGET_SIZE, "x", TARGET_SIZE)
print("Saved at:", output_path)