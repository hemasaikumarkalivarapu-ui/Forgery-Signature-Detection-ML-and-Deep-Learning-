import pandas as pd
import hashlib

from pathlib import Path
from PIL import Image


# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

FALSE_ACCEPTS = ROOT / "reports/tables/false_accept_cases.csv"

METADATA = ROOT / "dataset/processed/metadata.csv"

OUTPUT = ROOT / "reports/tables/false_accept_integrity_audit.csv"


# =====================================
# LOAD FILES
# =====================================

df = pd.read_csv(FALSE_ACCEPTS)

metadata = pd.read_csv(METADATA)

metadata["filename"] = metadata["filename"].astype(str)

metadata = metadata.set_index("filename")

results = []


# =====================================
# HASH FUNCTION
# =====================================

def get_hash(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


# =====================================
# AUDIT EACH PAIR
# =====================================

print("\nFALSE ACCEPTANCE INTEGRITY AUDIT")

for _, row in df.iterrows():

    path1 = ROOT / row["image1"]
    path2 = ROOT / row["image2"]

    file1 = path1.name
    file2 = path2.name

    print("\nChecking:", file1, "vs", file2)

    if not path1.exists() or not path2.exists():

        print("ERROR: Missing image")

        continue

    # Metadata verification

    if file1 not in metadata.index or file2 not in metadata.index:

        print("ERROR: Missing metadata")

        continue

    meta1 = metadata.loc[file1]
    meta2 = metadata.loc[file2]

    if isinstance(meta1, pd.DataFrame) or isinstance(meta2, pd.DataFrame):

        print("ERROR: Duplicate metadata filenames")

        continue

    # Image properties

    with Image.open(path1) as img1:

        size1 = img1.size
        mode1 = img1.mode

    with Image.open(path2) as img2:

        size2 = img2.size
        mode2 = img2.mode

    # File hashes

    hash1 = get_hash(path1)
    hash2 = get_hash(path2)

    exact_duplicate = hash1 == hash2

    # Validation

    writer_match = (
        int(meta1["writer_id"]) ==
        int(meta2["writer_id"]) ==
        int(row["writer_id"])
    )

    category_match = (
        str(meta1["category"]).lower() == "genuine"
        and
        str(meta2["category"]).lower() == "forged"
    )

    result = {

        "writer_id": row["writer_id"],

        "image1": file1,

        "image2": file2,

        "distance": row["distance"],

        "metadata_writer_match": writer_match,

        "category_match": category_match,

        "exact_duplicate": exact_duplicate,

        "image1_size": str(size1),

        "image2_size": str(size2),

        "image1_mode": mode1,

        "image2_mode": mode2,

        "hash1": hash1,

        "hash2": hash2

    }

    results.append(result)

    print("Writer match:", writer_match)

    print("Category match:", category_match)

    print("Exact duplicate:", exact_duplicate)

    print("Image 1 size:", size1)

    print("Image 2 size:", size2)


# =====================================
# SAVE REPORT
# =====================================

audit = pd.DataFrame(results)

audit.to_csv(OUTPUT, index=False)

print("\n===================================")

print("INTEGRITY AUDIT COMPLETED")

print("Total audited pairs:", len(audit))

if len(audit):

    print(
        "Writer mismatches:",
        (~audit["metadata_writer_match"]).sum()
    )

    print(
        "Category mismatches:",
        (~audit["category_match"]).sum()
    )

    print(
        "Exact duplicate pairs:",
        audit["exact_duplicate"].sum()
    )

print("\nSaved:", OUTPUT)