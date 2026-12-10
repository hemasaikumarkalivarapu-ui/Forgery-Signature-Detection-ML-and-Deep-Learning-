import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    accuracy_score
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from models.siamese_cnn import SiameseNetwork
from training.signature_dataset import create_dataloaders


# ==========================================
# DEVICE AND PATHS
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = ROOT / "models" / "best_siamese_model.pth"

GRAPH_DIR = ROOT / "reports" / "graphs"

TABLE_DIR = ROOT / "reports" / "tables"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\n==========================================")
print(" SIGNATURE FORGERY DETECTION")
print(" ROC AND EER ANALYSIS")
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

threshold = float(checkpoint["threshold"])

print("Device:", DEVICE)

print("Checkpoint epoch:", checkpoint["epoch"])

print("Selected threshold:", threshold)


# ==========================================
# LOAD TEST DATASET
# ==========================================

print("\n========== LOADING TEST DATA ==========")

_, _, test_loader = create_dataloaders()

print("Test pairs:", len(test_loader.dataset))


# ==========================================
# COLLECT MODEL DISTANCES
# ==========================================

print("\n========== RUNNING MODEL INFERENCE ==========")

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


distances = np.asarray(
    all_distances,
    dtype=np.float64
)

labels = np.asarray(
    all_labels,
    dtype=np.int64
)

# 1 = Genuine
# 0 = Forged

if not np.isfinite(distances).all():
    raise ValueError("Non-finite distances detected!")

if not np.isin(labels, [0, 1]).all():
    raise ValueError("Invalid test labels detected!")

print("Inference completed.")

print("Total samples:", len(distances))


# ==========================================
# ROC CURVE
# ==========================================

print("\n========== ROC ANALYSIS ==========")

# Smaller distance means more likely genuine.
# Therefore, negative distance is used as the score.

scores = -distances

fpr, tpr, roc_thresholds = roc_curve(
    labels,
    scores,
    pos_label=1,
    drop_intermediate=False
)

auc = roc_auc_score(
    labels,
    scores
)

print("ROC-AUC:", auc)


# ==========================================
# FAR AND FRR CALCULATION
# ==========================================

# Genuine is the positive class.
# FPR = False Acceptance Rate.
# FNR = False Rejection Rate.

far = fpr

frr = 1.0 - tpr


# ==========================================
# EQUAL ERROR RATE
# ==========================================

print("\n========== EER CALCULATION ==========")

difference = far - frr

crossings = np.where(
    np.diff(np.sign(difference)) != 0
)[0]

if len(crossings) > 0:

    index = crossings[0]

    x1 = difference[index]

    x2 = difference[index + 1]

    if np.isclose(x1, x2):

        weight = 0.5

    else:

        weight = -x1 / (x2 - x1)

    eer = (
        far[index]
        + weight * (far[index + 1] - far[index])
    )

    distance_thresholds = -roc_thresholds

    eer_threshold = (
        distance_thresholds[index]
        + weight * (
            distance_thresholds[index + 1]
            - distance_thresholds[index]
        )
    )

else:

    index = np.argmin(
        np.abs(far - frr)
    )

    eer = (far[index] + frr[index]) / 2

    eer_threshold = -roc_thresholds[index]

print("Equal Error Rate:", eer * 100, "%")

print("EER Distance Threshold:", eer_threshold)


# ==========================================
# SELECTED THRESHOLD PERFORMANCE
# ==========================================

print("\n========== SELECTED THRESHOLD ANALYSIS ==========")

predictions = (
    distances <= threshold
).astype(int)

cm = confusion_matrix(
    labels,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(
    labels,
    predictions
) * 100

selected_far = (
    fp / (fp + tn)
    if (fp + tn) else 0
)

selected_frr = (
    fn / (fn + tp)
    if (fn + tp) else 0
)

print("Threshold:", threshold)

print("Accuracy:", accuracy, "%")

print("False Acceptance Rate:", selected_far * 100, "%")

print("False Rejection Rate:", selected_frr * 100, "%")

print("\nConfusion Matrix:")

print(cm)


# ==========================================
# GENUINE AND FORGED DISTANCES
# ==========================================

genuine_distances = distances[
    labels == 1
]

forged_distances = distances[
    labels == 0
]

print("\n========== DISTANCE STATISTICS ==========")

print("\nGENUINE")

print("Count:", len(genuine_distances))

print("Mean:", genuine_distances.mean())

print("Median:", np.median(genuine_distances))

print("Maximum:", genuine_distances.max())


print("\nFORGED")

print("Count:", len(forged_distances))

print("Mean:", forged_distances.mean())

print("Median:", np.median(forged_distances))

print("Minimum:", forged_distances.min())


# ==========================================
# GRAPH 1: ROC CURVE
# ==========================================

print("\n========== GENERATING ROC CURVE ==========")

plt.figure(figsize=(9, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Acceptance Rate")

plt.ylabel("Genuine Acceptance Rate")

plt.title("Siamese CNN - ROC Curve")

plt.legend()

plt.grid(True)

plt.savefig(
    GRAPH_DIR / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# GRAPH 2: FAR VS FRR
# ==========================================

print("Generating FAR vs FRR curve...")

finite_thresholds = np.isfinite(roc_thresholds)

distance_thresholds = -roc_thresholds[finite_thresholds]

plt.figure(figsize=(9, 6))

plt.plot(
    distance_thresholds,
    far[finite_thresholds] * 100,
    label="FAR"
)

plt.plot(
    distance_thresholds,
    frr[finite_thresholds] * 100,
    label="FRR"
)

plt.axvline(
    threshold,
    linestyle="--",
    label="Selected Threshold"
)

plt.axvline(
    eer_threshold,
    linestyle=":",
    label="EER Threshold"
)

plt.xlabel("Distance Threshold")

plt.ylabel("Error Rate (%)")

plt.title("Siamese CNN - FAR vs FRR")

plt.legend()

plt.grid(True)

plt.savefig(
    GRAPH_DIR / "far_frr_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# GRAPH 3: DISTANCE DISTRIBUTION
# ==========================================

print("Generating distance histogram...")

plt.figure(figsize=(10, 6))

plt.hist(
    genuine_distances,
    bins=30,
    alpha=0.6,
    label="Genuine Signatures"
)

plt.hist(
    forged_distances,
    bins=30,
    alpha=0.6,
    label="Forged Signatures"
)

plt.axvline(
    threshold,
    linestyle="--",
    label="Selected Threshold"
)

plt.xlabel("Euclidean Distance")

plt.ylabel("Frequency")

plt.title("Genuine vs Forged Distance Distribution")

plt.legend()

plt.grid(True)

plt.savefig(
    GRAPH_DIR / "distance_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# SAVE NUMERICAL RESULTS
# ==========================================

print("\n========== SAVING EVALUATION RESULTS ==========")

results = {

    "Metric": [
        "Test Samples",
        "Accuracy (%)",
        "ROC-AUC",
        "Equal Error Rate (%)",
        "EER Threshold",
        "Selected Threshold",
        "FAR (%)",
        "FRR (%)",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "True Positives"
    ],

    "Value": [
        len(labels),
        accuracy,
        auc,
        eer * 100,
        eer_threshold,
        threshold,
        selected_far * 100,
        selected_frr * 100,
        tn,
        fp,
        fn,
        tp
    ]

}

results_df = pd.DataFrame(results)

results_df.to_csv(
    TABLE_DIR / "roc_eer_results.csv",
    index=False
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n==========================================")

print(" ADVANCED EVALUATION COMPLETED")

print("==========================================")

print("\nROC-AUC:", round(auc, 6))

print("EER:", round(eer * 100, 4), "%")

print("Selected Threshold:", threshold)

print("Test Accuracy:", round(accuracy, 4), "%")

print("\nGENERATED GRAPHS:")

print(GRAPH_DIR / "roc_curve.png")

print(GRAPH_DIR / "far_frr_curve.png")

print(GRAPH_DIR / "distance_distribution.png")

print("\nGENERATED TABLE:")

print(TABLE_DIR / "roc_eer_results.csv")

print("\nADVANCED MODEL EVALUATION FINISHED!")