import cv2
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "dataset/processed"

folders = {
    "Genuine Grayscale": PROCESSED / "grayscale/genuine",
    "Forged Grayscale": PROCESSED / "grayscale/forged",
    "Genuine Binary": PROCESSED / "binary/genuine",
    "Forged Binary": PROCESSED / "binary/forged"
}

print("\n========== PROCESSED DATASET VERIFICATION ==========\n")

total = 0

for name, folder in folders.items():

    files = list(folder.glob("*.png"))

    valid = 0
    invalid = 0

    for file in files:

        image = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)

        if image is not None and image.shape == (224, 224):
            valid += 1
        else:
            invalid += 1

    total += valid

    print(f"{name}")
    print("Total images:", len(files))
    print("Valid images:", valid)
    print("Invalid images:", invalid)
    print("-" * 40)


# Verify metadata
metadata_path = PROCESSED / "metadata.csv"

df = pd.read_csv(metadata_path)

print("\nMETADATA VERIFICATION")

print("Total records:", len(df))
print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nUnique writers:", df["writer_id"].nunique())

print("\nTotal valid processed images:", total)

if total == 5280 and len(df) == 2640:
    print("\nALL DATASET CHECKS PASSED!")

else:
    print("\nCHECK DATASET COUNTS!")