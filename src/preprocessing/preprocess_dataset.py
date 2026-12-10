import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

PROCESSED_DIR = ROOT / "dataset/processed"

GRAY_DIR = PROCESSED_DIR / "grayscale"
BINARY_DIR = PROCESSED_DIR / "binary"

TARGET_SIZE = 224
PADDING_RATIO = 0.10

# ==========================================
# PREPROCESSING FUNCTION
# ==========================================

def normalize_illumination(image):
    """Remove uneven shadows/paper gradients so phone photos match clean white scans."""
    ksize = max(51, (min(image.shape[:2]) // 6) | 1)
    background = cv2.GaussianBlur(image, (ksize, ksize), 0)
    background = np.maximum(background, 1).astype(np.float32)
    normalized = np.clip((image.astype(np.float32) / background) * 255.0, 0, 255)
    # Snap bright paper pixels (>= 230) to pure white (255)
    normalized = np.where(normalized >= 230, 255.0, normalized)
    return normalized.astype(np.uint8)


def preprocess_gray_array(image, clean_lighting=False):
    """Clean, tightly crop, square-pad, and resize a grayscale signature array."""
    if image is None or image.size == 0:
        raise ValueError("Unable to load image")

    if clean_lighting:
        image = normalize_illumination(image)

    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    num_labels, labels, stats, _ = (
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

    cropped_gray = image[y1:y2, x1:x2]
    cropped_binary = clean_mask[y1:y2, x1:x2]

    crop_h, crop_w = cropped_gray.shape

    side = max(crop_h, crop_w)

    offset_x = (side - crop_w) // 2
    offset_y = (side - crop_h) // 2

    gray_square = np.full(
        (side, side), 255, dtype=np.uint8
    )

    binary_square = np.zeros(
        (side, side), dtype=np.uint8
    )

    gray_square[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ] = cropped_gray

    binary_square[
        offset_y:offset_y + crop_h,
        offset_x:offset_x + crop_w
    ] = cropped_binary

    gray_resized = cv2.resize(
        gray_square,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_AREA
    )

    binary_resized = cv2.resize(
        binary_square,
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    return gray_resized, binary_resized


def preprocess_signature(image_path):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to load image")

    return preprocess_gray_array(image)


# ==========================================
# PROCESS COMPLETE DATASET
# ==========================================

def main():

    records = []
    errors = []

    categories = [
        ("genuine", GENUINE_DIR, "original"),
        ("forged", FORGED_DIR, "forgeries")
    ]

    for category, source_dir, prefix in categories:

        gray_output = GRAY_DIR / category
        binary_output = BINARY_DIR / category

        gray_output.mkdir(parents=True, exist_ok=True)
        binary_output.mkdir(parents=True, exist_ok=True)

        files = sorted(source_dir.glob("*.png"))

        print(f"\nProcessing {category}: {len(files)} images")

        for index, image_path in enumerate(files, start=1):

            try:

                gray, binary = preprocess_signature(image_path)

                gray_path = gray_output / image_path.name
                binary_path = binary_output / image_path.name

                if not cv2.imwrite(str(gray_path), gray):
                    raise IOError("Grayscale image save failed")

                if not cv2.imwrite(str(binary_path), binary):
                    raise IOError("Binary image save failed")

                # Extract writer ID
                writer_id = int(
                    image_path.stem.replace(
                        f"{prefix}_", ""
                    ).split("_")[0]
                )

                records.append({
                    "filename": image_path.name,
                    "category": category,
                    "label": 0 if category == "genuine" else 1,
                    "writer_id": writer_id,
                    "width": TARGET_SIZE,
                    "height": TARGET_SIZE
                })

                if index % 100 == 0 or index == len(files):

                    print(
                        f"{category}: {index}/{len(files)} completed"
                    )

            except Exception as error:

                errors.append({
                    "filename": image_path.name,
                    "category": category,
                    "error": str(error)
                })

                print("ERROR:", image_path.name, error)

    # ======================================
    # SAVE METADATA
    # ======================================

    metadata = pd.DataFrame(records)

    metadata_path = PROCESSED_DIR / "metadata.csv"

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata.to_csv(metadata_path, index=False)

    # Save error report
    error_path = PROCESSED_DIR / "preprocessing_errors.csv"

    pd.DataFrame(errors).to_csv(
        error_path,
        index=False
    )

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total processed:", len(records))
    print("Genuine:", sum(
        r["category"] == "genuine" for r in records
    ))

    print("Forged:", sum(
        r["category"] == "forged" for r in records
    ))

    print("Errors:", len(errors))

    print("Metadata:", metadata_path)

    if len(errors) == 0 and len(records) == 2640:
        print("\nALL 2640 IMAGES PROCESSED SUCCESSFULLY!")

    else:
        print("\nINVESTIGATION REQUIRED!")


if __name__ == "__main__":
    main()