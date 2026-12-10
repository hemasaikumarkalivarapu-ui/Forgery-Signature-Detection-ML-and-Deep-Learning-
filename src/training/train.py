import sys
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ==========================================
# PROJECT PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from models.siamese_cnn import SiameseNetwork
from models.contrastive_loss import ContrastiveLoss
from training.signature_dataset import create_dataloaders


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

EPOCHS = 100

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001

PATIENCE = 12

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "graphs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# GPU INFORMATION
# ==========================================

print("\n========== TRAINING CONFIGURATION ==========")

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        ),
        "GB"
    )


# ==========================================
# LOAD DATA
# ==========================================

print("\n========== LOADING DATASET ==========")

train_loader, val_loader, test_loader = create_dataloaders()

print("Training pairs:", len(train_loader.dataset))
print("Validation pairs:", len(val_loader.dataset))
print("Testing pairs:", len(test_loader.dataset))


# ==========================================
# INITIALIZE MODEL
# ==========================================

print("\n========== INITIALIZING MODEL ==========")

model = SiameseNetwork().to(DEVICE)

criterion = ContrastiveLoss(margin=1.0)

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=4,
    min_lr=1e-7
)


# ==========================================
# TRAINING HISTORY
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}


# ==========================================
# ACCURACY CALCULATION
# ==========================================

def calculate_accuracy(distances, labels, threshold):

    predictions = (distances <= threshold).float()

    correct = (predictions == labels).sum().item()

    return correct


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for image1, image2, labels in train_loader:

        image1 = image1.to(DEVICE)
        image2 = image2.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        _, _, distances = model(image1, image2)

        loss = criterion(distances, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        correct += calculate_accuracy(
            distances.detach().view(-1),
            labels,
            0.5
        )

        total += batch_size

    average_loss = total_loss / total

    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    total_loss = 0.0
    all_distances = []
    all_labels = []

    with torch.no_grad():

        for image1, image2, labels in val_loader:

            image1 = image1.to(DEVICE)
            image2 = image2.to(DEVICE)
            labels = labels.to(DEVICE)

            _, _, distances = model(image1, image2)

            loss = criterion(distances, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            all_distances.extend(
                distances.view(-1).cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    average_loss = total_loss / len(val_loader.dataset)

    return average_loss, all_distances, all_labels


# ==========================================
# IMPROVED VALIDATION THRESHOLD SELECTION
# ==========================================

def find_best_threshold(distances, labels):

    distances = np.asarray(distances, dtype=np.float64)

    labels = np.asarray(labels, dtype=np.int64)

    # Genuine = 1
    # Forged = 0

    unique_distances = np.unique(distances)

    # Generate candidate thresholds

    midpoints = (
        unique_distances[:-1] +
        (unique_distances[1:] - unique_distances[:-1]) / 2
    )

    candidates = np.concatenate([

        [np.nextafter(unique_distances[0], -np.inf)],

        midpoints,

        [np.nextafter(unique_distances[-1], np.inf)]

    ])

    best_threshold = None

    best_balanced_accuracy = -1

    best_far = float("inf")

    for threshold in candidates:

        predictions = (distances <= threshold).astype(int)

        genuine_mask = labels == 1

        forged_mask = labels == 0

        genuine_recall = np.mean(
            predictions[genuine_mask] == 1
        )

        forged_recall = np.mean(
            predictions[forged_mask] == 0
        )

        balanced_accuracy = (
            genuine_recall + forged_recall
        ) / 2

        far = np.mean(
            predictions[forged_mask] == 1
        )

        # Maximize balanced accuracy.
        # Break ties by minimizing FAR.
        # If still tied, prefer the smaller threshold.

        if (
            balanced_accuracy > best_balanced_accuracy
            or (
                np.isclose(
                    balanced_accuracy,
                    best_balanced_accuracy
                )
                and far < best_far
            )
            or (
                np.isclose(
                    balanced_accuracy,
                    best_balanced_accuracy
                )
                and np.isclose(far, best_far)
                and (
                    best_threshold is None
                    or threshold < best_threshold
                )
            )
        ):

            best_balanced_accuracy = balanced_accuracy

            best_far = far

            best_threshold = threshold

    return best_threshold, best_balanced_accuracy * 100


# ==========================================
# MAIN TRAINING LOOP
# ==========================================

print("\n========== STARTING TRAINING ==========")

best_val_loss = float("inf")

early_stop_counter = 0

best_threshold = 0.5

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_distances, val_labels = validate()

    threshold, val_accuracy = find_best_threshold(
        val_distances,
        val_labels
    )

    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)

    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_accuracy)

    history["val_accuracy"].append(val_accuracy)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}]"
    )

    print(f"Training Loss: {train_loss:.5f}")

    print(f"Validation Loss: {val_loss:.5f}")

    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    print(f"Best Threshold: {threshold:.2f}")

    print(f"Learning Rate: {current_lr:.7f}")

    # Save best model

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_threshold = threshold

        early_stop_counter = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "threshold": best_threshold,
                "history": history
            },
            MODEL_DIR / "best_siamese_model.pth"
        )

        print("BEST MODEL CHECKPOINT SAVED!")

    else:

        early_stop_counter += 1

    # Early stopping

    if early_stop_counter >= PATIENCE:

        print("\nEARLY STOPPING ACTIVATED!")

        break


# ==========================================
# SAVE TRAINING GRAPHS
# ==========================================

print("\n========== GENERATING TRAINING GRAPHS ==========")

plt.figure(figsize=(10, 5))

plt.plot(history["train_loss"], label="Training Loss")

plt.plot(history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Siamese CNN - Loss Curve")

plt.legend()

plt.grid(True)

plt.savefig(
    REPORT_DIR / "training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.title("Siamese CNN - Accuracy Curve")

plt.legend()

plt.grid(True)

plt.savefig(
    REPORT_DIR / "training_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# TRAINING SUMMARY
# ==========================================

print("\n========== TRAINING COMPLETED ==========")

print("Best Validation Loss:", best_val_loss)

print("Selected Threshold:", best_threshold)

print(
    "Best Model:",
    MODEL_DIR / "best_siamese_model.pth"
)

print("Loss Graph:", REPORT_DIR / "training_loss.png")

print("Accuracy Graph:", REPORT_DIR / "training_accuracy.png")

print("\nSIAMESE CNN TRAINING COMPLETED SUCCESSFULLY!")