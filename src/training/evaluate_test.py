import sys
import torch
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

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


# ==========================================
# LOAD CHECKPOINT
# ==========================================

print("\n========== TEST DATASET EVALUATION ==========")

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

_, _, test_loader = create_dataloaders()

threshold = checkpoint["threshold"]

print("Device:", DEVICE)
print("Threshold:", threshold)
print("Test pairs:", len(test_loader.dataset))


# ==========================================
# MODEL PREDICTION
# ==========================================

all_distances = []
all_labels = []

with torch.no_grad():

    for image1, image2, labels in test_loader:

        image1 = image1.to(DEVICE)
        image2 = image2.to(DEVICE)

        _, _, distances = model(image1, image2)

        all_distances.extend(
            distances.flatten().cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


distances = np.array(all_distances)

labels = np.array(all_labels).astype(int)

predictions = (distances <= threshold).astype(int)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    labels,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ==========================================
# PERFORMANCE METRICS
# ==========================================

accuracy = (tp + tn) / len(labels) * 100

precision = tp / (tp + fp) if tp + fp else 0

recall = tp / (tp + fn) if tp + fn else 0

far = fp / (fp + tn) if fp + tn else 0

frr = fn / (fn + tp) if fn + tp else 0

auc = roc_auc_score(
    labels,
    -distances
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

print("                 Predicted")

print("              Forged  Genuine")

print(f"Actual Forged    {tn:4d}    {fp:4d}")

print(f"Actual Genuine   {fn:4d}    {tp:4d}")


print("\n========== TEST PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}%")

print(f"Precision: {precision:.6f}")

print(f"Recall:    {recall:.6f}")

print(f"FAR:       {far * 100:.4f}%")

print(f"FRR:       {frr * 100:.4f}%")

print(f"ROC-AUC:   {auc:.6f}")


print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        labels,
        predictions,
        target_names=["Forged", "Genuine"],
        zero_division=0
    )
)


# ==========================================
# DETAILED CLASS-WISE DISTANCE ANALYSIS
# ==========================================

print("\n========== DETAILED DISTANCE ANALYSIS ==========")

genuine_distances = distances[labels == 1]

forged_distances = distances[labels == 0]


print("\nGENUINE SIGNATURE PAIRS")

print("Count:", len(genuine_distances))

print("Minimum:", genuine_distances.min())

print("Maximum:", genuine_distances.max())

print("Mean:", genuine_distances.mean())

print("Median:", np.median(genuine_distances))

print("\nFORGED SIGNATURE PAIRS")

print("Count:", len(forged_distances))

print("Minimum:", forged_distances.min())

print("Maximum:", forged_distances.max())

print("Mean:", forged_distances.mean())

print("Median:", np.median(forged_distances))


print("\n========== CLASS SEPARATION ==========")

max_genuine = genuine_distances.max()

min_forged = forged_distances.min()

print("Maximum genuine distance:", max_genuine)

print("Minimum forged distance:", min_forged)

print("Selected threshold:", threshold)


if max_genuine < min_forged:

    print("\nPERFECT DISTANCE SEPARATION EXISTS!")

    print(
        "Available threshold interval:",
        max_genuine,
        "to",
        min_forged
    )

    midpoint = (max_genuine + min_forged) / 2

    print("Diagnostic midpoint:", midpoint)

else:

    print("\nDISTANCE OVERLAP DETECTED!")