import pandas as pd
import random

from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT / "dataset/processed/splits/dataset_split.csv"

IMAGE_DIR = ROOT / "dataset/processed/grayscale"

OUTPUT_DIR = ROOT / "dataset/processed/pairs"

RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(METADATA_PATH)

df["category"] = df["category"].str.lower()

print("\n========== SIAMESE PAIR GENERATION ==========")

print("Total images:", len(df))

# ==========================================
# GROUP IMAGES
# ==========================================

writer_data = defaultdict(
    lambda: defaultdict(list)
)

for _, row in df.iterrows():

    writer = int(row["writer_id"])

    category = row["category"]

    image_path = IMAGE_DIR / category / row["filename"]

    if not image_path.exists():
        raise FileNotFoundError(
            f"Missing image: {image_path}"
        )

    writer_data[writer][category].append(
        image_path
    )


# ==========================================
# GENERATE PAIRS
# ==========================================

splits = ["train", "validation", "test"]

all_pairs = {
    split: [] for split in splits
}

for writer, categories in writer_data.items():

    genuine = sorted(
        categories["genuine"]
    )

    forged = sorted(
        categories["forged"]
    )

    # Verify dataset balance

    if len(genuine) != 24 or len(forged) != 24:

        raise ValueError(
            f"Writer {writer}: Unexpected image count"
        )

    writer_split = df.loc[
        df["writer_id"] == writer, "split"
    ].iloc[0]

    rng = random.Random(
        RANDOM_SEED + writer
    )

    shuffled_forged = forged.copy()

    rng.shuffle(shuffled_forged)

    # --------------------------------------
    # POSITIVE PAIRS
    # Genuine + Genuine = 1
    # --------------------------------------

    for i in range(24):

        image1 = genuine[i]

        image2 = genuine[(i + 1) % 24]

        all_pairs[writer_split].append({

            "image1": image1.relative_to(ROOT).as_posix(),

            "image2": image2.relative_to(ROOT).as_posix(),

            "writer_id": writer,

            "pair_label": 1,

            "pair_type": "genuine"

        })

    # --------------------------------------
    # NEGATIVE PAIRS
    # Genuine + Forged = 0
    # --------------------------------------

    for i in range(24):

        image1 = genuine[i]

        image2 = shuffled_forged[i]

        all_pairs[writer_split].append({

            "image1": image1.relative_to(ROOT).as_posix(),

            "image2": image2.relative_to(ROOT).as_posix(),

            "writer_id": writer,

            "pair_label": 0,

            "pair_type": "forged"

        })


# ==========================================
# SAVE PAIRS
# ==========================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for split, pairs in all_pairs.items():

    pair_df = pd.DataFrame(pairs)

    output_file = OUTPUT_DIR / f"{split}_pairs.csv"

    pair_df.to_csv(
        output_file,
        index=False
    )

    print(f"\n{split.upper()}")

    print("Total pairs:", len(pair_df))

    print(
        "Positive pairs:",
        len(pair_df[pair_df["pair_label"] == 1])
    )

    print(
        "Negative pairs:",
        len(pair_df[pair_df["pair_label"] == 0])
    )

    print("Saved:", output_file)


# ==========================================
# FINAL VERIFICATION
# ==========================================

print("\n========== FINAL SUMMARY ==========")

for split, pairs in all_pairs.items():

    print(
        f"{split}: {len(pairs)} pairs"
    )

assert len(all_pairs["train"]) == 1584

assert len(all_pairs["validation"]) == 528

assert len(all_pairs["test"]) == 528

print("\nPAIR GENERATION COMPLETED SUCCESSFULLY!")

print("Writer separation maintained.")

print("Positive and negative pairs balanced.")