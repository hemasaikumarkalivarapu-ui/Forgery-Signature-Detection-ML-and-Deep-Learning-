import pandas as pd
import random
from pathlib import Path

# =====================================
# PROJECT CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = ROOT / "dataset/processed/metadata.csv"

OUTPUT_DIR = ROOT / "dataset/processed/splits"

RANDOM_SEED = 42

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20


# =====================================
# LOAD METADATA
# =====================================

df = pd.read_csv(METADATA_PATH)

writers = sorted(df["writer_id"].unique().tolist())

print("\n========== DATASET SPLITTING ==========")

print("Total writers:", len(writers))


# =====================================
# SHUFFLE WRITERS
# =====================================

random.seed(RANDOM_SEED)

random.shuffle(writers)

total = len(writers)

train_count = int(total * TRAIN_RATIO)
val_count = int(total * VAL_RATIO)

train_writers = writers[:train_count]

val_writers = writers[
    train_count:train_count + val_count
]

test_writers = writers[
    train_count + val_count:
]


# =====================================
# CREATE SPLIT MAPPING
# =====================================

split_mapping = {}

for writer in train_writers:
    split_mapping[writer] = "train"

for writer in val_writers:
    split_mapping[writer] = "validation"

for writer in test_writers:
    split_mapping[writer] = "test"


df["split"] = df["writer_id"].map(split_mapping)


# =====================================
# VERIFY WRITER INDEPENDENCE
# =====================================

train_set = set(train_writers)
val_set = set(val_writers)
test_set = set(test_writers)

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

assert len(train_set | val_set | test_set) == 55

print("\nWRITER DISTRIBUTION")

print("Training writers:", len(train_set))
print("Validation writers:", len(val_set))
print("Testing writers:", len(test_set))


# =====================================
# IMAGE DISTRIBUTION
# =====================================

print("\nIMAGE DISTRIBUTION")

print(
    pd.crosstab(
        df["split"],
        df["category"]
    )
)


# =====================================
# SAVE SPLIT INFORMATION
# =====================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_DIR / "dataset_split.csv",
    index=False
)

writer_df = pd.DataFrame({
    "writer_id": list(split_mapping.keys()),
    "split": list(split_mapping.values())
})

writer_df.to_csv(
    OUTPUT_DIR / "writer_split.csv",
    index=False
)


# =====================================
# FINAL SUMMARY
# =====================================

print("\n========== SPLITTING SUMMARY ==========")

print("Training images:", len(df[df["split"] == "train"]))

print("Validation images:", len(df[df["split"] == "validation"]))

print("Testing images:", len(df[df["split"] == "test"]))

print("\nWriter leakage:", "NONE")

print("\nFiles saved successfully!")

print("\nDATASET SPLITTING COMPLETED!")