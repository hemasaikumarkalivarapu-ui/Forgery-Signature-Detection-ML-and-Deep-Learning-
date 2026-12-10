import pandas as pd
from pathlib import Path

# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

RECORDS = ROOT / "reports/tables/writer_distance_records.csv"

TEST_PAIRS = ROOT / "dataset/processed/pairs/test_pairs.csv"

OUTPUT = ROOT / "reports/tables/false_accept_cases.csv"


# =====================================
# LOAD DATA
# =====================================

print("\nSIGNATURE FORGERY DETECTION")
print("FALSE ACCEPTANCE INVESTIGATION")

records = pd.read_csv(RECORDS)

pairs = pd.read_csv(TEST_PAIRS)


# =====================================
# EXTRACT TEST RECORDS
# =====================================

test_records = records[
    records["split"] == "test"
].reset_index(drop=True)

if len(test_records) != len(pairs):

    raise ValueError(
        "Test records and test pair CSV lengths do not match."
    )


# =====================================
# MATCH IMAGE PATHS
# =====================================

test_records["image1"] = pairs["image1"].values

test_records["image2"] = pairs["image2"].values

if "pair_type" in pairs.columns:

    test_records["pair_type"] = pairs["pair_type"].values


# =====================================
# IDENTIFY FALSE ACCEPTANCES
# =====================================

false_accepts = test_records[
    (test_records["actual_label"] == 0) &
    (test_records["predicted_label"] == 1)
].copy()


# =====================================
# DISPLAY RESULTS
# =====================================

print("\n========== FALSE ACCEPTANCE RESULTS ==========")

print("Total test pairs:", len(test_records))

print("False acceptances:", len(false_accepts))

print("\nWriter-wise false acceptances:")

print(
    false_accepts.groupby("writer_id").size()
)


print("\nFALSE ACCEPTED SIGNATURE PAIRS:")

print(
    false_accepts[
        [
            "writer_id",
            "image1",
            "image2",
            "distance"
        ]
    ].to_string(index=False)
)


# =====================================
# SAVE RESULTS
# =====================================

false_accepts.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved report:")

print(OUTPUT)

print("\nINVESTIGATION DATA GENERATED SUCCESSFULLY!")