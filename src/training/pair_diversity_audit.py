import pandas as pd

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

PAIR_DIR = ROOT / "dataset/processed/pairs"


FILES = [
    "train_pairs.csv",
    "validation_pairs.csv",
    "test_pairs.csv"
]


# ==========================================
# AUDIT FUNCTION
# ==========================================

def audit_pairs(filename):

    df = pd.read_csv(PAIR_DIR / filename)

    print("\n" + "=" * 55)

    print("FILE:", filename)

    print("=" * 55)

    print("Total pairs:", len(df))

    print("\nPair distribution:")

    print(df["pair_label"].value_counts())

    print("\nUnique writers:")

    print(df["writer_id"].nunique())

    # Check duplicate pairs irrespective of order

    df["pair_key"] = df.apply(
        lambda row: tuple(sorted([
            row["image1"],
            row["image2"]
        ])),
        axis=1
    )

    print(
        "\nDuplicate pairs:",
        df["pair_key"].duplicated().sum()
    )

    print(
        "Unique pair combinations:",
        df["pair_key"].nunique()
    )

    # Check image usage

    images = pd.concat([
        df["image1"],
        df["image2"]
    ])

    print(
        "\nUnique images used:",
        images.nunique()
    )

    print(
        "Total image appearances:",
        len(images)
    )

    # Writer-wise distribution

    print("\nWriter-wise pair distribution:")

    print(
        df.groupby(
            ["writer_id", "pair_label"]
        ).size().unstack(fill_value=0)
    )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    for filename in FILES:

        audit_pairs(filename)

    print("\nPAIR DIVERSITY AUDIT COMPLETED!")