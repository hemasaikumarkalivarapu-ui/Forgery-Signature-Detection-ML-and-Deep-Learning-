import re
from pathlib import Path
from PIL import Image

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Dataset paths
GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

# Expected dataset information
EXPECTED_WRITERS = 55
EXPECTED_PER_WRITER = 24


def inspect_signatures(folder, pattern):

    files = list(folder.glob("*.png"))

    writer_data = {}
    valid_images = 0
    invalid_images = []

    for file in files:

        match = re.fullmatch(pattern, file.name)

        if not match:
            continue

        writer_id = int(match.group(1))
        signature_id = int(match.group(2))

        writer_data.setdefault(writer_id, []).append(signature_id)

        try:
            with Image.open(file) as img:
                img.verify()

            valid_images += 1

        except Exception:
            invalid_images.append(file.name)

    return files, writer_data, valid_images, invalid_images


# Inspect genuine signatures
genuine_files, genuine_data, genuine_valid, genuine_invalid = (
    inspect_signatures(
        GENUINE_DIR,
        r"original_(\d+)_(\d+)\.png"
    )
)

# Inspect forged signatures
forged_files, forged_data, forged_valid, forged_invalid = (
    inspect_signatures(
        FORGED_DIR,
        r"forgeries_(\d+)_(\d+)\.png"
    )
)


# Display results
print("\n========== CEDAR DATASET REPORT ==========\n")

print("GENUINE SIGNATURES")
print("Total images:", len(genuine_files))
print("Valid images:", genuine_valid)
print("Writers:", len(genuine_data))

print("\nFORGED SIGNATURES")
print("Total images:", len(forged_files))
print("Valid images:", forged_valid)
print("Writers:", len(forged_data))


# Check writer distribution
print("\nWRITER DISTRIBUTION")

for writer_id in sorted(genuine_data):

    genuine_count = len(genuine_data[writer_id])
    forged_count = len(forged_data.get(writer_id, []))

    print(
        f"Writer {writer_id}: "
        f"Genuine={genuine_count}, "
        f"Forged={forged_count}"
    )


# Check paired filenames
genuine_pairs = {
    (writer, signature)
    for writer, signatures in genuine_data.items()
    for signature in signatures
}

forged_pairs = {
    (writer, signature)
    for writer, signatures in forged_data.items()
    for signature in signatures
}

print("\nPAIR VALIDATION")

print("Matching genuine/forged filenames:",
      len(genuine_pairs & forged_pairs))

print("Unmatched genuine filenames:",
      len(genuine_pairs - forged_pairs))

print("Unmatched forged filenames:",
      len(forged_pairs - genuine_pairs))

print("\nINVALID IMAGES")
print("Genuine:", len(genuine_invalid))
print("Forged:", len(forged_invalid))

print("\n========== INSPECTION COMPLETED ==========")