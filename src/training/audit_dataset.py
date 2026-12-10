import sys
import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"

PAIR_DIR = PROCESSED_DIR / "pairs"

SPLITS = ["train", "validation", "test"]

PAIR_FILES = {
    "train": PAIR_DIR / "train_pairs.csv",
    "validation": PAIR_DIR / "validation_pairs.csv",
    "test": PAIR_DIR / "test_pairs.csv"
}


# ==========================================
# AUDIT SUMMARY
# ==========================================

errors = []
warnings = []

def report_error(message):
    errors.append(message)
    print("[ERROR]", message)


def report_warning(message):
    warnings.append(message)
    print("[WARNING]", message)


def report_pass(message):
    print("[PASS]", message)


# ==========================================
# FIND METADATA FILE
# ==========================================

def find_metadata():

    required_columns = {
        "filename",
        "category",
        "label",
        "writer_id",
        "split"
    }

    candidates = [
        PROCESSED_DIR / "metadata.csv",
        PROCESSED_DIR / "metadata_with_split.csv",
        DATASET_DIR / "metadata.csv"
    ]

    for path in candidates:

        if path.exists():

            df = pd.read_csv(path)

            if required_columns.issubset(df.columns):

                return path, df

    # Search other CSV files if necessary

    for path in DATASET_DIR.rglob("*.csv"):

        if path in PAIR_FILES.values():
            continue

        try:
            df = pd.read_csv(path)

            if required_columns.issubset(df.columns):

                return path, df

        except Exception:
            continue

    raise FileNotFoundError(
        "Metadata CSV with filename, category, label, "
        "writer_id and split columns was not found."
    )


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    print("\n========== LOADING DATA ==========")

    metadata_path, metadata = find_metadata()

    print("Metadata:", metadata_path)

    print("Metadata records:", len(metadata))

    pairs = {}

    for split, path in PAIR_FILES.items():

        if not path.exists():

            report_error(
                f"Missing pair file: {path}"
            )

            continue

        pairs[split] = pd.read_csv(path)

        print(
            f"{split.capitalize()} pairs:",
            len(pairs[split])
        )

    return metadata, pairs


# ==========================================
# METADATA INTEGRITY
# ==========================================

def audit_metadata(df):

    print("\n========== METADATA INTEGRITY ==========")

    required = [
        "filename",
        "category",
        "label",
        "writer_id",
        "split"
    ]

    for column in required:

        if column not in df.columns:

            report_error(
                f"Missing metadata column: {column}"
            )

            return

    # Missing values

    for column in required:

        missing = df[column].isna().sum()

        if missing:

            report_error(
                f"{column} contains {missing} missing values"
            )

        else:

            report_pass(
                f"No missing values in {column}"
            )

    # Duplicate filenames

    duplicates = df["filename"].duplicated().sum()

    if duplicates:

        report_error(
            f"Duplicate filenames: {duplicates}"
        )

    else:

        report_pass("No duplicate filenames")

    # Valid labels

    invalid_labels = set(df["label"].dropna().unique()) - {0, 1}

    if invalid_labels:

        report_error(
            f"Invalid labels: {invalid_labels}"
        )

    else:

        report_pass("All labels are valid binary labels")

    # Valid splits

    invalid_splits = (
        set(df["split"].dropna().unique()) - set(SPLITS)
    )

    if invalid_splits:

        report_error(
            f"Invalid split names: {invalid_splits}"
        )

    else:

        report_pass("All split names are valid")


# ==========================================
# WRITER SEPARATION AUDIT
# ==========================================

def audit_writer_separation(df):

    print("\n========== WRITER SEPARATION AUDIT ==========")

    writer_splits = df.groupby("writer_id")["split"].nunique()

    inconsistent = writer_splits[writer_splits > 1]

    if len(inconsistent):

        report_error(
            f"{len(inconsistent)} writers appear in multiple splits"
        )

        print("Affected writers:", inconsistent.index.tolist()[:20])

    else:

        report_pass(
            "No writer leakage between dataset splits"
        )

    # Display writer counts

    for split in SPLITS:

        subset = df[df["split"] == split]

        print(
            f"{split.capitalize()} unique writers:",
            subset["writer_id"].nunique()
        )

    # Explicit overlap check

    writer_sets = {
        split: set(
            df.loc[df["split"] == split, "writer_id"]
        )
        for split in SPLITS
    }

    comparisons = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    for first, second in comparisons:

        overlap = writer_sets[first] & writer_sets[second]

        if overlap:

            report_error(
                f"Writer overlap between {first} and {second}: "
                f"{len(overlap)}"
            )

        else:

            report_pass(
                f"No writer overlap: {first} vs {second}"
            )


# ==========================================
# IMAGE SPLIT AUDIT
# ==========================================

def audit_image_separation(df):

    print("\n========== IMAGE SPLIT AUDIT ==========")

    # Check image leakage

    image_splits = df.groupby("filename")["split"].nunique()

    overlap = image_splits[image_splits > 1]

    if len(overlap):

        report_error(
            f"{len(overlap)} images appear in multiple splits"
        )

    else:

        report_pass(
            "No image leakage between splits"
        )

    # Build an index of existing image filenames.
    # Images can exist in binary, grayscale and raw directories.

    print("\nIndexing dataset image files...")

    available_filenames = {
        path.name
        for path in DATASET_DIR.rglob("*")
        if path.is_file()
    }

    print(
        "Available image filenames:",
        len(available_filenames)
    )

    # Verify metadata images

    missing_images = []

    for filename in df["filename"].dropna():

        if str(filename) not in available_filenames:

            missing_images.append(str(filename))

    if missing_images:

        report_error(
            f"Missing image files: {len(missing_images)}"
        )

        print("Examples:", missing_images[:10])

    else:

        report_pass(
            "All metadata image filenames exist in dataset directories"
        )


# ==========================================
# CLASS DISTRIBUTION AUDIT
# ==========================================

def audit_class_distribution(df):

    print("\n========== CLASS DISTRIBUTION ==========")

    print(
        "\n",
        pd.crosstab(
            df["split"],
            [df["category"], df["label"]]
        )
    )

    for split in SPLITS:

        subset = df[df["split"] == split]

        print(f"\n{split.upper()}")

        print("Images:", len(subset))

        print(
            "Genuine images:",
            (subset["label"] == 1).sum()
        )

        print(
            "Forged images:",
            (subset["label"] == 0).sum()
        )


# ==========================================
# PAIR INTEGRITY AUDIT
# ==========================================

def audit_pairs(pairs):

    print("\n========== PAIR INTEGRITY AUDIT ==========")

    required = [
        "image1",
        "image2",
        "pair_label"
    ]

    for split, df in pairs.items():

        print(f"\n{split.upper()}")

        if not all(column in df.columns for column in required):

            report_error(
                f"{split}: Invalid pair CSV columns"
            )

            continue

        # Missing values

        if df[required].isna().any().any():

            report_error(
                f"{split}: Missing values in pair CSV"
            )

        else:

            report_pass(
                f"{split}: No missing pair values"
            )

        # Valid labels

        invalid = set(df["pair_label"].unique()) - {0, 1}

        if invalid:

            report_error(
                f"{split}: Invalid pair labels {invalid}"
            )

        else:

            report_pass(
                f"{split}: Valid binary pair labels"
            )

        # Self-pairs

        self_pairs = (
            df["image1"].astype(str)
            == df["image2"].astype(str)
        ).sum()

        if self_pairs:

            report_error(
                f"{split}: {self_pairs} self-pairs detected"
            )

        else:

            report_pass(
                f"{split}: No self-pairs"
            )

        # Duplicate unordered pairs

        pair_keys = df.apply(
            lambda row: tuple(
                sorted([
                    str(row["image1"]),
                    str(row["image2"])
                ])
            ),
            axis=1
        )

        duplicates = pair_keys.duplicated().sum()

        if duplicates:

            report_warning(
                f"{split}: {duplicates} duplicate unordered pairs"
            )

        else:

            report_pass(
                f"{split}: No duplicate unordered pairs"
            )

        # Class balance

        positive = (df["pair_label"] == 1).sum()

        negative = (df["pair_label"] == 0).sum()

        print("Positive pairs:", positive)

        print("Negative pairs:", negative)

        print("Total pairs:", len(df))

        if positive == negative:

            report_pass(
                f"{split}: Balanced positive and negative pairs"
            )

        else:

            report_warning(
                f"{split}: Pair classes are imbalanced"
            )


# ==========================================
# PAIR IMAGE SPLIT VERIFICATION
# ==========================================

def audit_pair_split_membership(metadata, pairs):

    print("\n========== PAIR SPLIT MEMBERSHIP ==========")

    image_to_split = {}

    for _, row in metadata.iterrows():

        image_to_split[str(row["filename"])] = str(row["split"])

    for split, df in pairs.items():

        invalid = []

        missing = []

        for _, row in df.iterrows():

            for column in ["image1", "image2"]:

                image_path = str(row[column])

                filename = Path(image_path).name

                actual_split = image_to_split.get(filename)

                if actual_split is None:

                    missing.append(filename)

                elif actual_split != split:

                    invalid.append(
                        (filename, actual_split, split)
                    )

        if missing:

            report_error(
                f"{split}: {len(missing)} pair images "
                "not found in metadata"
            )

            print("Examples:", missing[:10])

        else:

            report_pass(
                f"{split}: All pair images exist in metadata"
            )

        if invalid:

            report_error(
                f"{split}: {len(invalid)} images belong "
                "to another split"
            )

            print("Examples:", invalid[:10])

        else:

            report_pass(
                f"{split}: All pairs belong to the correct split"
            )


# ==========================================
# FINAL AUDIT SUMMARY
# ==========================================

def final_summary():

    print("\n" + "=" * 50)

    print("FINAL DATASET AUDIT SUMMARY")

    print("=" * 50)

    print("Total errors:", len(errors))

    print("Total warnings:", len(warnings))

    if errors:

        print("\nDATASET AUDIT FAILED")

        print("Resolve the errors before proceeding.")

    elif warnings:

        print("\nDATASET AUDIT PASSED WITH WARNINGS")

        print("Review the warnings before proceeding.")

    else:

        print("\nDATASET AUDIT PASSED SUCCESSFULLY!")

        print("No integrity issues detected by these checks.")

    print("=" * 50)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\n")
    print("=" * 50)
    print("SIGNATURE FORGERY DETECTION")
    print("DATASET INTEGRITY AUDIT")
    print("=" * 50)

    try:

        metadata, pairs = load_data()

        audit_metadata(metadata)

        audit_writer_separation(metadata)

        audit_image_separation(metadata)

        audit_class_distribution(metadata)

        audit_pairs(pairs)

        audit_pair_split_membership(metadata, pairs)

        final_summary()

    except Exception as e:

        print("\nAUDIT EXECUTION FAILED!")

        print("Reason:", str(e))

        raise