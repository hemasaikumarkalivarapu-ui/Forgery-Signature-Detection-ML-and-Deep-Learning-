import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# =====================================
# PROJECT CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

OUTPUT_DIR = ROOT / "reports/tables"

WRITERS = [1, 10, 25, 40, 55]
SIGNATURES = [1, 12, 24]

TARGET_SIZE = 224
PADDING_RATIO = 0.10


# =====================================
# PREPROCESSING FUNCTION
# =====================================

def preprocess_signature(image_path):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Image loading failed")

    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    clean_mask = np.zeros_like(binary)

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 5:
            clean_mask[labels == i] = 255

    points = cv2.findNonZero(clean_mask)

    if points is None:
        raise ValueError("No signature detected")

    x, y, w, h = cv2.boundingRect(points)

    pad_x = int(w * PADDING_RATIO)
    pad_y = int(h * PADDING_RATIO)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)

    cropped = image[y1:y2, x1:x2]

    crop_h, crop_w = cropped.shape

    side = max(crop_h, crop_w)

    square = np.full(
        (side, side),
        255,
        dtype=np.uint8
    )

    offset_x = (side - crop_w) // 2
    offset_y = (side - crop_h) // 2

    square[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ] = cropped

    resized = cv2.resize(
        square,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_AREA
    )

    binary_resized = cv2.resize(
        cv2.copyMakeBorder(
            clean_mask[y1:y2, x1:x2],
            offset_y,
            side - crop_h - offset_y,
            offset_x,
            side - crop_w - offset_x,
            cv2.BORDER_CONSTANT,
            value=0
        ),
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    return resized, binary_resized


# =====================================
# MULTI-WRITER VALIDATION
# =====================================

results = []

print("\n========== MULTI-WRITER VALIDATION ==========\n")

for category, folder, prefix in [
    ("Genuine", GENUINE_DIR, "original"),
    ("Forged", FORGED_DIR, "forgeries")
]:

    for writer in WRITERS:

        for signature in SIGNATURES:

            filename = f"{prefix}_{writer}_{signature}.png"

            image_path = folder / filename

            try:

                grayscale, binary = preprocess_signature(image_path)

                valid_dimensions = (
                    grayscale.shape == (224, 224)
                    and binary.shape == (224, 224)
                )

                valid_pixels = (
                    np.isfinite(grayscale).all()
                    and np.isfinite(binary).all()
                )

                foreground_pixels = np.count_nonzero(binary)

                valid_foreground = foreground_pixels > 0

                passed = (
                    valid_dimensions
                    and valid_pixels
                    and valid_foreground
                )

                results.append({
                    "filename": filename,
                    "category": category,
                    "writer": writer,
                    "dimensions_valid": valid_dimensions,
                    "pixels_valid": valid_pixels,
                    "foreground_pixels": foreground_pixels,
                    "status": "PASS" if passed else "FAIL"
                })

                print(
                    f"{filename}: "
                    f"{'PASS' if passed else 'FAIL'}"
                )

            except Exception as error:

                results.append({
                    "filename": filename,
                    "category": category,
                    "writer": writer,
                    "dimensions_valid": False,
                    "pixels_valid": False,
                    "foreground_pixels": 0,
                    "status": "ERROR"
                })

                print(f"{filename}: ERROR - {error}")


# =====================================
# FINAL REPORT
# =====================================

df = pd.DataFrame(results)

total = len(df)
passed = (df["status"] == "PASS").sum()
failed = total - passed

print("\n========== VALIDATION SUMMARY ==========")

print("Total images tested:", total)
print("Passed:", passed)
print("Failed:", failed)

print("\nCATEGORY RESULTS")

print(
    df.groupby(["category", "status"]).size()
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT_DIR / "geometry_validation.csv"

df.to_csv(report_path, index=False)

print("\nReport saved at:", report_path)

if failed == 0:
    print("\nALL TESTS PASSED!")
else:
    print("\nSOME TESTS FAILED. INVESTIGATION REQUIRED.")