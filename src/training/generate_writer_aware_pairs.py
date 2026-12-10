import random
from itertools import combinations
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT / "dataset/processed/metadata.csv"
WRITER_SPLIT_PATH = ROOT / "dataset/processed/splits/writer_split.csv"

IMAGE_ROOT = ROOT / "dataset/processed/grayscale"

OUTPUT_DIR = ROOT / "dataset/experimental/writer_aware_pairs"

SEED = 42

random.seed(SEED)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

metadata = pd.read_csv(METADATA_PATH)
writer_splits = pd.read_csv(WRITER_SPLIT_PATH)

required_columns = {
    "filename", "category", "label", "writer_id"
}

if not required_columns.issubset(metadata.columns):
    raise ValueError("Required columns are missing from metadata.csv")

if not {"writer_id", "split"}.issubset(writer_splits.columns):
    raise ValueError("Required columns are missing from writer_split.csv")


# --------------------------------------------------
# PREPARE IMAGE PATHS
# --------------------------------------------------

metadata["image_path"] = metadata.apply(
    lambda row: (
        Path("dataset/processed/grayscale")
        / str(row["category"])
        / str(row["filename"])
    ).as_posix(),
    axis=1
)

# Check that every image exists.
missing_images = [
    path for path in metadata["image_path"]
    if not (ROOT / path).is_file()
]

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} images are missing. "
        f"First missing image: {missing_images[0]}"
    )


# --------------------------------------------------
# GENERATE PAIRS FOR ONE SPLIT
# --------------------------------------------------

def generate_pairs_for_split(split_name, split_writers):

    split_data = metadata[
        metadata["writer_id"].isin(split_writers)
    ].copy()

    writer_groups = {
        writer_id: group
        for writer_id, group in split_data.groupby("writer_id")
    }

    positive_pairs = []
    same_writer_negative_pairs = []
    different_writer_negative_pairs = []

    # ----------------------------------------------
    # 1. SAME-WRITER GENUINE-GENUINE
    # Label 1 = Similar
    # ----------------------------------------------

    for writer_id, group in writer_groups.items():

        genuine = group[
            group["category"] == "genuine"
        ]["image_path"].tolist()

        if len(genuine) < 2:
            raise ValueError(
                f"Writer {writer_id} has insufficient genuine images."
            )

        for image1, image2 in combinations(sorted(genuine), 2):

            positive_pairs.append({
                "image1": image1,
                "image2": image2,
                "writer_id": writer_id,
                "pair_label": 1,
                "pair_type": "same_writer_genuine"
            })

    # ----------------------------------------------
    # 2. SAME-WRITER GENUINE-FORGED
    # Label 0 = Dissimilar
    # ----------------------------------------------

    for writer_id, group in writer_groups.items():

        genuine = group[
            group["category"] == "genuine"
        ]["image_path"].tolist()

        forged = group[
            group["category"] == "forged"
        ]["image_path"].tolist()

        candidates = [
            (g, f) for g in sorted(genuine)
            for f in sorted(forged)
        ]

        same_writer_negative_pairs.extend([
            {
                "image1": g,
                "image2": f,
                "writer_id": writer_id,
                "pair_label": 0,
                "pair_type": "same_writer_genuine_forged"
            }
            for g, f in candidates
        ])

    # ----------------------------------------------
    # 3. DIFFERENT-WRITER GENUINE-GENUINE
    # Label 0 = Dissimilar
    # ----------------------------------------------

    cross_writer_candidates = []

    writer_ids = sorted(writer_groups)

    for writer1, writer2 in combinations(writer_ids, 2):

        genuine1 = writer_groups[writer1]
        genuine2 = writer_groups[writer2]

        genuine1 = sorted(
            genuine1[genuine1["category"] == "genuine"][
                "image_path"
            ].tolist()
        )

        genuine2 = sorted(
            genuine2[genuine2["category"] == "genuine"][
                "image_path"
            ].tolist()
        )

        for image1 in genuine1:
            for image2 in genuine2:

                cross_writer_candidates.append({
                    "image1": image1,
                    "image2": image2,
                    "writer_id": f"{writer1}_{writer2}",
                    "pair_label": 0,
                    "pair_type": "different_writer_genuine"
                })

    # ----------------------------------------------
    # BALANCE THE DATASET
    # ----------------------------------------------

    positive_count = len(positive_pairs)

    negative_per_type = positive_count // 2

    if len(same_writer_negative_pairs) < negative_per_type:
        raise ValueError("Not enough same-writer negative pairs.")

    if len(cross_writer_candidates) < negative_per_type:
        raise ValueError("Not enough cross-writer negative pairs.")

    same_writer_negative_pairs = random.sample(
        same_writer_negative_pairs,
        negative_per_type
    )

    different_writer_negative_pairs = random.sample(
        cross_writer_candidates,
        negative_per_type
    )

    # Combine all pair types.
    all_pairs = (
        positive_pairs
        + same_writer_negative_pairs
        + different_writer_negative_pairs
    )

    random.shuffle(all_pairs)

    result = pd.DataFrame(all_pairs)

    # ----------------------------------------------
    # SAVE CSV
    # ----------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{split_name}_pairs.csv"

    result.to_csv(output_path, index=False)

    print(f"\n{split_name.upper()} PAIRS GENERATED")
    print("-" * 45)
    print("Total pairs:", len(result))
    print("\nPair type distribution:")
    print(result["pair_type"].value_counts())

    print("\nLabel distribution:")
    print(result["pair_label"].value_counts())

    print("Saved:", output_path.relative_to(ROOT))

    return result


# --------------------------------------------------
# GENERATE TRAIN / VALIDATION / TEST PAIRS
# --------------------------------------------------

for split_name in ["train", "validation", "test"]:

    split_writers = writer_splits.loc[
        writer_splits["split"] == split_name,
        "writer_id"
    ].tolist()

    generate_pairs_for_split(split_name, split_writers)


# --------------------------------------------------
# FINAL WRITER SEPARATION CHECK
# --------------------------------------------------

split_writer_sets = {
    name: set(
        writer_splits.loc[
            writer_splits["split"] == name,
            "writer_id"
        ]
    )
    for name in ["train", "validation", "test"]
}

assert split_writer_sets["train"].isdisjoint(
    split_writer_sets["validation"]
)

assert split_writer_sets["train"].isdisjoint(
    split_writer_sets["test"]
)

assert split_writer_sets["validation"].isdisjoint(
    split_writer_sets["test"]
)

print("\n" + "=" * 45)
print("WRITER-AWARE PAIR GENERATION COMPLETED")
print("=" * 45)
print("Train writers:", len(split_writer_sets["train"]))
print("Validation writers:", len(split_writer_sets["validation"]))
print("Test writers:", len(split_writer_sets["test"]))
print("Writer overlap: NONE")
print("Original dataset and model: UNCHANGED")