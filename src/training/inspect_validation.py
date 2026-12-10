import sys
import torch
import numpy as np

from pathlib import Path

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
# LOAD MODEL
# ==========================================

print("\n========== VALIDATION DISTANCE ANALYSIS ==========")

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

train_loader, val_loader, test_loader = create_dataloaders()

print("Device:", DEVICE)

print("Checkpoint epoch:", checkpoint["epoch"])

print("Selected threshold:", checkpoint["threshold"])


# ==========================================
# COLLECT VALIDATION DISTANCES
# ==========================================

distances = []
labels_list = []

with torch.no_grad():

    for image1, image2, labels in val_loader:

        image1 = image1.to(DEVICE)

        image2 = image2.to(DEVICE)

        _, _, distance = model(image1, image2)

        distances.extend(
            distance.flatten().cpu().numpy()
        )

        labels_list.extend(
            labels.numpy()
        )


distances = np.array(distances)

labels = np.array(labels_list)


# ==========================================
# SEPARATE CLASSES
# ==========================================

genuine_distances = distances[labels == 1]

forged_distances = distances[labels == 0]


# ==========================================
# DISPLAY STATISTICS
# ==========================================

print("\nGENUINE PAIR DISTANCES")

print("Count:", len(genuine_distances))

print("Minimum:", genuine_distances.min())

print("Maximum:", genuine_distances.max())

print("Mean:", genuine_distances.mean())

print("Median:", np.median(genuine_distances))


print("\nFORGED PAIR DISTANCES")

print("Count:", len(forged_distances))

print("Minimum:", forged_distances.min())

print("Maximum:", forged_distances.max())

print("Mean:", forged_distances.mean())

print("Median:", np.median(forged_distances))


# ==========================================
# THRESHOLD VERIFICATION
# ==========================================

threshold = checkpoint["threshold"]

predictions = (distances <= threshold).astype(int)

accuracy = np.mean(predictions == labels) * 100

print("\nTHRESHOLD VERIFICATION")

print("Threshold:", threshold)

print("Validation Accuracy:", accuracy, "%")

print("Correct predictions:", np.sum(predictions == labels))

print("Incorrect predictions:", np.sum(predictions != labels))


# ==========================================
# CLASS SEPARATION
# ==========================================

print("\nCLASS SEPARATION")

print(
    "Maximum genuine distance:",
    genuine_distances.max()
)

print(
    "Minimum forged distance:",
    forged_distances.min()
)

if genuine_distances.max() < forged_distances.min():

    print("PERFECT DISTANCE SEPARATION OBSERVED")

else:

    print("DISTANCE OVERLAP DETECTED")


print("\nVALIDATION ANALYSIS COMPLETED!")