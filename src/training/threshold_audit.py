import sys
import numpy as np
import torch

from pathlib import Path

# ==========================================
# PROJECT PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from models.siamese_cnn import SiameseNetwork
from training.signature_dataset import create_dataloaders


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = ROOT / "models" / "best_siamese_model.pth"

REPORT_DIR = ROOT / "reports" / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD MODEL
# ==========================================

print("\n==========================================")
print("       SIGNATURE FORGERY DETECTION")
print("           THRESHOLD AUDIT")
print("==========================================")

print("\n========== LOADING MODEL ==========")

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

model = SiameseNetwork().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Device:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Saved threshold:", checkpoint["threshold"])


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

print("\n========== LOADING VALIDATION DATA ==========")

_, val_loader, _ = create_dataloaders()

print("Validation pairs:", len(val_loader.dataset))


# ==========================================
# COLLECT DISTANCES
# ==========================================

print("\n========== RUNNING VALIDATION INFERENCE ==========")

all_distances = []
all_labels = []

with torch.no_grad():

    for image1, image2, labels in val_loader:

        image1 = image1.to(DEVICE)
        image2 = image2.to(DEVICE)

        _, _, distances = model(image1, image2)

        all_distances.extend(
            distances.flatten().cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


distances = np.asarray(all_distances)

labels = np.asarray(all_labels).astype(int)


# ==========================================
# SEPARATE GENUINE AND FORGED DISTANCES
# ==========================================

genuine = distances[labels == 1]

forged = distances[labels == 0]

if len(genuine) == 0 or len(forged) == 0:
    raise ValueError("Validation dataset must contain both classes.")


# ==========================================
# DISTANCE STATISTICS
# ==========================================

print("\n========== GENUINE DISTANCE STATISTICS ==========")

print("Count:", len(genuine))
print("Minimum:", genuine.min())
print("Maximum:", genuine.max())
print("Mean:", genuine.mean())
print("Median:", np.median(genuine))


print("\n========== FORGED DISTANCE STATISTICS ==========")

print("Count:", len(forged))
print("Minimum:", forged.min())
print("Maximum:", forged.max())
print("Mean:", forged.mean())
print("Median:", np.median(forged))


# ==========================================
# CLASS SEPARATION
# ==========================================

max_genuine = genuine.max()

min_forged = forged.min()

print("\n========== CLASS SEPARATION ==========")

print("Maximum genuine distance:", max_genuine)
print("Minimum forged distance:", min_forged)

if max_genuine < min_forged:

    separation_gap = min_forged - max_genuine

    midpoint = (max_genuine + min_forged) / 2

    print("\nPERFECT VALIDATION SEPARATION!")

    print("Separation gap:", separation_gap)

    print("Validation midpoint threshold:", midpoint)

else:

    midpoint = None

    print("\nVALIDATION DISTANCE OVERLAP DETECTED!")


# ==========================================
# THRESHOLD PERFORMANCE ANALYSIS
# ==========================================

print("\n========== THRESHOLD PERFORMANCE ==========")

# Evaluate every possible classification boundary.

unique_distances = np.unique(distances)

thresholds = np.concatenate((
    [np.nextafter(unique_distances[0], -np.inf)],
    (unique_distances[:-1] + unique_distances[1:]) / 2,
    [np.nextafter(unique_distances[-1], np.inf)]
))

results = []

for threshold in thresholds:

    predictions = (distances <= threshold).astype(int)

    # Genuine = 1, Forged = 0

    genuine_accepted = np.sum(
        (predictions == 1) & (labels == 1)
    )

    forged_accepted = np.sum(
        (predictions == 1) & (labels == 0)
    )

    genuine_rejected = np.sum(
        (predictions == 0) & (labels == 1)
    )

    forged_rejected = np.sum(
        (predictions == 0) & (labels == 0)
    )

    FAR = forged_accepted / len(forged)

    FRR = genuine_rejected / len(genuine)

    accuracy = np.mean(predictions == labels) * 100

    results.append((
        threshold,
        accuracy,
        FAR * 100,
        FRR * 100
    ))


results = np.asarray(results)

best_accuracy_index = np.argmax(results[:, 1])

eer_index = np.argmin(
    np.abs(results[:, 2] - results[:, 3])
)

best_accuracy_threshold = results[
    best_accuracy_index, 0
]

eer_threshold = results[
    eer_index, 0
]

print("Saved checkpoint threshold:", checkpoint["threshold"])

print("\nBest validation accuracy:", results[best_accuracy_index, 1], "%")

print("Best accuracy threshold:", best_accuracy_threshold)

print("\nValidation EER:", (
    results[eer_index, 2] + results[eer_index, 3]
) / 2, "%")

print("Validation EER threshold:", eer_threshold)


# ==========================================
# CHECK SAVED THRESHOLD
# ==========================================

print("\n========== SAVED THRESHOLD VERIFICATION ==========")

saved_threshold = float(checkpoint["threshold"])

saved_predictions = (
    distances <= saved_threshold
).astype(int)

saved_accuracy = np.mean(
    saved_predictions == labels
) * 100

saved_far = np.sum(
    (saved_predictions == 1) & (labels == 0)
) / len(forged) * 100

saved_frr = np.sum(
    (saved_predictions == 0) & (labels == 1)
) / len(genuine) * 100

print("Saved threshold:", saved_threshold)
print("Validation accuracy:", saved_accuracy, "%")
print("Validation FAR:", saved_far, "%")
print("Validation FRR:", saved_frr, "%")


# ==========================================
# THRESHOLD DIAGNOSIS
# ==========================================

print("\n========== THRESHOLD DIAGNOSIS ==========")

if midpoint is not None:

    print("A valid threshold interval exists.")

    print(
        "Interval:",
        max_genuine,
        "to",
        min_forged
    )

    if saved_threshold >= max_genuine and saved_threshold < min_forged:

        print("Saved threshold lies inside the separation interval.")

    else:

        print("WARNING: Saved threshold is outside the separation interval.")

else:

    print("Validation classes overlap.")

    print("Use validation EER and FAR/FRR analysis for threshold selection.")


# ==========================================
# SAVE AUDIT RESULTS
# ==========================================

report_path = REPORT_DIR / "threshold_audit.csv"

np.savetxt(
    report_path,
    results,
    delimiter=",",
    header="threshold,accuracy_percent,FAR_percent,FRR_percent",
    comments="",
    fmt="%.10f"
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("          THRESHOLD AUDIT SUMMARY")
print("==========================================")

print("Validation pairs:", len(distances))

print("Genuine pairs:", len(genuine))

print("Forged pairs:", len(forged))

print("Saved threshold:", saved_threshold)

print("Best accuracy threshold:", best_accuracy_threshold)

print("EER threshold:", eer_threshold)

print("Audit report:", report_path)

print("\nTHRESHOLD AUDIT COMPLETED!")