import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Dataset directories
DATASET_DIRS = {
    "Genuine": ROOT / "dataset/raw/CEDAR/signatures/full_org",
    "Forged": ROOT / "dataset/raw/CEDAR/signatures/full_forg"
}

# Store image information
image_data = []

print("\n========== NUMERICAL EDA ==========\n")

for category, folder in DATASET_DIRS.items():

    print(f"Analyzing {category} signatures...")

    for image_path in sorted(folder.glob("*.png")):

        with Image.open(image_path) as img:

            grayscale = img.convert("L")

            pixels = np.array(grayscale)

            width, height = img.size

            image_data.append({
                "filename": image_path.name,
                "category": category,
                "width": width,
                "height": height,
                "channels": len(img.getbands()),
                "format": img.format,
                "mean_intensity": float(np.mean(pixels)),
                "min_intensity": int(np.min(pixels)),
                "max_intensity": int(np.max(pixels)),
                "std_intensity": float(np.std(pixels)),
                "file_size_kb": image_path.stat().st_size / 1024
            })


# Create DataFrame
df = pd.DataFrame(image_data)

# Display dataset summary
print("\nTOTAL IMAGES:", len(df))

print("\nCATEGORY DISTRIBUTION")
print(df["category"].value_counts())

# Image dimensions
print("\nIMAGE DIMENSIONS")
print(df[["width", "height"]].describe())

# Pixel intensity
print("\nPIXEL INTENSITY STATISTICS")
print(
    df.groupby("category")[
        ["mean_intensity", "std_intensity"]
    ].mean()
)

# Image size
print("\nIMAGE FILE SIZE (KB)")
print(df["file_size_kb"].describe())

# Unique image dimensions
print("\nUNIQUE IMAGE DIMENSIONS:")
print(df.groupby(["width", "height"]).size())

# Save report
output_dir = ROOT / "reports/tables"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "cedar_numerical_eda.csv"

df.to_csv(output_file, index=False)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Report saved at:", output_file)