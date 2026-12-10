
import sys
import json
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, TensorDataset

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.siamese_cnn import SiameseNetwork
from src.models.contrastive_loss import ContrastiveLoss
from src.training.writer_aware_dataset import (
    create_writer_aware_dataloaders
)

METADATA_PATH = ROOT / "dataset/processed/metadata.csv"
SPLIT_PATH = ROOT / "dataset/processed/splits/writer_split.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/writer_aware"

MODEL_PATH = MODEL_DIR / "writer_aware_siamese_model_v2.pth"
THRESHOLD_PATH = REPORT_DIR / "decision_threshold_v2.json"

HISTORY_PATH = REPORT_DIR / "training_history_v2.csv"
VALIDATION_RESULTS_PATH = (
    REPORT_DIR / "validation_enrollment_results_v2.csv"
)

# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

EPOCHS = 100
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
PATIENCE = 12

MARGIN = 1.0
SEED = 42

ENROLLMENT_COUNT = 8
IMAGE_BATCH_SIZE = 64

TARGET_IMPOSTOR_FAR = 0.05
TARGET_FORGERY_FAR = 0.05

# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 60)
print("WRITER-AWARE SIAMESE TRAINING - VERSION 2")
print("=" * 60)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# IMAGE TRANSFORMATION
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(SPLIT_PATH)

    metadata = pd.read_csv(METADATA_PATH)
    splits = pd.read_csv(SPLIT_PATH)

    required_metadata = {
        "filename", "category", "writer_id"
    }

    required_splits = {
        "writer_id", "split"
    }

    if not required_metadata.issubset(metadata.columns):
        raise ValueError(
            "metadata.csv is missing required columns."
        )

    if not required_splits.issubset(splits.columns):
        raise ValueError(
            "writer_split.csv is missing required columns."
        )

    metadata["writer_id"] = metadata["writer_id"].astype(str)
    splits["writer_id"] = splits["writer_id"].astype(str)

    metadata["category"] = (
        metadata["category"].astype(str).str.lower()
    )

    if not set(metadata["category"].unique()).issubset(
        {"genuine", "forged"}
    ):
        raise ValueError(
            "Unexpected category in metadata.csv."
        )

    metadata["image_path"] = metadata.apply(
        lambda row: (
            ROOT
            / "dataset/processed/grayscale"
            / row["category"]
            / row["filename"]
        ),
        axis=1
    )

    missing = metadata.loc[
        ~metadata["image_path"].map(lambda p: p.is_file())
    ]

    if not missing.empty:
        raise FileNotFoundError(
            f"{len(missing)} signature images are missing. "
            f"First missing file: {missing.iloc[0]['image_path']}"
        )

    valid_splits = {"train", "validation", "test"}

    if not set(splits["split"].unique()).issubset(valid_splits):
        raise ValueError("Unexpected split name in writer_split.csv.")

    if splits["writer_id"].duplicated().any():
        raise ValueError("Duplicate writer IDs in writer_split.csv.")

    metadata_writers = set(metadata["writer_id"])
    split_writers = set(splits["writer_id"])

    if metadata_writers != split_writers:
        raise ValueError(
            "Writer IDs in metadata.csv and writer_split.csv do not match."
        )

    print("\nDataset loaded.")
    print("Total signatures:", len(metadata))
    print("Total writers:", metadata["writer_id"].nunique())
    print("\nWriter split counts:")
    print(splits["split"].value_counts())

    return metadata, splits


metadata, splits = load_metadata()


# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

train_loader, validation_loader, _ = (
    create_writer_aware_dataloaders()
)

print("\nTraining batches:", len(train_loader))
print("Validation pair batches:", len(validation_loader))


# --------------------------------------------------
# MODEL, LOSS AND OPTIMIZER
# --------------------------------------------------

model = SiameseNetwork().to(device)

criterion = ContrastiveLoss(margin=MARGIN)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5
)


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_samples = 0

    for image1, image2, labels in train_loader:

        image1 = image1.to(device)
        image2 = image2.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        _, _, distances = model(image1, image2)

        loss = criterion(distances, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Training loader is empty.")

    return total_loss / total_samples


# --------------------------------------------------
# PAIR-LEVEL VALIDATION LOSS
# Used for learning-rate scheduling only.
# --------------------------------------------------

def validate_pair_loss():

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for image1, image2, labels in validation_loader:

            image1 = image1.to(device)
            image2 = image2.to(device)
            labels = labels.to(device)

            _, _, distances = model(image1, image2)

            loss = criterion(distances, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Validation pair loader is empty.")

    return total_loss / total_samples


# --------------------------------------------------
# EXTRACT EMBEDDINGS FOR VALIDATION WRITERS ONLY
# --------------------------------------------------

def extract_validation_embeddings():

    validation_writers = set(
        splits.loc[
            splits["split"] == "validation",
            "writer_id"
        ].tolist()
    )

    validation_metadata = metadata[
        metadata["writer_id"].isin(validation_writers)
    ].copy()

    paths = validation_metadata["image_path"].tolist()

    embedding_cache = {}

    model.eval()

    print("\nExtracting validation embeddings...")

    with torch.no_grad():

        for start in range(0, len(paths), IMAGE_BATCH_SIZE):

            batch_paths = paths[
                start:start + IMAGE_BATCH_SIZE
            ]

            images = torch.stack([
                transform(
                    Image.open(path).convert("L")
                )
                for path in batch_paths
            ]).to(device)

            embeddings = model.cnn(images).cpu().numpy()

            for path, embedding in zip(
                batch_paths,
                embeddings
            ):
                embedding_cache[str(path)] = embedding

    print("Validation embeddings:", len(embedding_cache))

    return validation_metadata, embedding_cache


# --------------------------------------------------
# DETERMINISTIC REFERENCE / QUERY SELECTION
# --------------------------------------------------

def writer_seed(writer_id):

    value = f"{SEED}_{writer_id}".encode("utf-8")

    digest = hashlib.sha256(value).hexdigest()

    return int(digest[:8], 16)


# --------------------------------------------------
# AVERAGE DISTANCE TO EIGHT REFERENCES
# --------------------------------------------------

def average_reference_distance(query, references):

    distances = np.linalg.norm(
        references - query,
        axis=1
    )

    return float(np.mean(distances))


# --------------------------------------------------
# BUILD ENROLLMENT-LEVEL VALIDATION DATA
# --------------------------------------------------

def build_enrollment_validation():

    validation_metadata, embedding_cache = (
        extract_validation_embeddings()
    )

    writer_signatures = {}

    writer_ids = sorted(
        validation_metadata["writer_id"].unique()
    )

    if len(writer_ids) < 2:
        raise ValueError(
            "At least two validation writers are required."
        )

    for writer_id in writer_ids:

        group = validation_metadata[
            validation_metadata["writer_id"] == writer_id
        ]

        genuine = sorted(
            group.loc[
                group["category"] == "genuine",
                "image_path"
            ].tolist(),
            key=str
        )

        forged = sorted(
            group.loc[
                group["category"] == "forged",
                "image_path"
            ].tolist(),
            key=str
        )

        if len(genuine) <= ENROLLMENT_COUNT:
            raise ValueError(
                f"Writer {writer_id} needs more than "
                f"{ENROLLMENT_COUNT} genuine signatures."
            )

        rng = np.random.default_rng(
            writer_seed(writer_id)
        )

        shuffled_indices = rng.permutation(len(genuine))

        reference_indices = shuffled_indices[:ENROLLMENT_COUNT]
        query_indices = shuffled_indices[ENROLLMENT_COUNT:]

        references = [
            genuine[i] for i in reference_indices
        ]

        genuine_queries = [
            genuine[i] for i in query_indices
        ]

        writer_signatures[writer_id] = {
            "references": references,
            "genuine_queries": genuine_queries,
            "forged_queries": forged
        }

    records = []

    for claimed_writer, data in writer_signatures.items():

        reference_embeddings = np.stack([
            embedding_cache[str(path)]
            for path in data["references"]
        ])

        # Genuine queries from the claimed writer.
        for path in data["genuine_queries"]:

            query = embedding_cache[str(path)]

            distance = average_reference_distance(
                query,
                reference_embeddings
            )

            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "genuine",
                "distance": distance,
                "label": 1
            })

        # Forged queries claiming the same writer.
        for path in data["forged_queries"]:

            query = embedding_cache[str(path)]

            distance = average_reference_distance(
                query,
                reference_embeddings
            )

            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "forged",
                "distance": distance,
                "label": 0
            })

        # Genuine queries from other writers.
        for actual_writer, other_data in writer_signatures.items():

            if actual_writer == claimed_writer:
                continue

            for path in other_data["genuine_queries"]:

                query = embedding_cache[str(path)]

                distance = average_reference_distance(
                    query,
                    reference_embeddings
                )

                records.append({
                    "claimed_writer": claimed_writer,
                    "actual_writer": actual_writer,
                    "query_type": "impostor",
                    "distance": distance,
                    "label": 0
                })

    result = pd.DataFrame(records)

    if result.empty:
        raise RuntimeError(
            "Enrollment validation produced no records."
        )

    return result


# --------------------------------------------------
# SELECT THRESHOLD WITH SEPARATE FAR CONSTRAINTS
# --------------------------------------------------

def select_enrollment_threshold(data):

    distances = data["distance"].to_numpy(dtype=float)

    genuine_mask = (
        data["query_type"].to_numpy() == "genuine"
    )

    forged_mask = (
        data["query_type"].to_numpy() == "forged"
    )

    impostor_mask = (
        data["query_type"].to_numpy() == "impostor"
    )

    if not genuine_mask.any():
        raise ValueError("No genuine validation queries.")

    if not forged_mask.any():
        raise ValueError("No forged validation queries.")

    if not impostor_mask.any():
        raise ValueError("No impostor validation queries.")

    unique_distances = np.unique(distances)

    candidates = np.concatenate([
        [np.nextafter(unique_distances[0], -np.inf)],
        (
            unique_distances[:-1] + unique_distances[1:]
        ) / 2,
        [np.nextafter(unique_distances[-1], np.inf)]
    ])

    best = None

    for threshold in candidates:

        predictions = (
            distances < threshold
        ).astype(int)

        genuine_acceptance = np.mean(
            predictions[genuine_mask] == 1
        )

        forgery_far = np.mean(
            predictions[forged_mask] == 1
        )

        impostor_far = np.mean(
            predictions[impostor_mask] == 1
        )

        valid = (
            impostor_far <= TARGET_IMPOSTOR_FAR
            and forgery_far <= TARGET_FORGERY_FAR
        )

        if not valid:
            continue

        negative_mask = ~genuine_mask

        negative_rejection = np.mean(
            predictions[negative_mask] == 0
        )

        balanced_accuracy = (
            genuine_acceptance + negative_rejection
        ) / 2

        score = (
            genuine_acceptance,
            balanced_accuracy,
            -max(impostor_far, forgery_far)
        )

        if best is None or score > best["score"]:

            best = {
                "threshold": float(threshold),
                "genuine_acceptance": float(genuine_acceptance),
                "impostor_far": float(impostor_far),
                "forgery_far": float(forgery_far),
                "balanced_accuracy": float(balanced_accuracy),
                "score": score
            }

    if best is None:

        raise RuntimeError(
            "No validation threshold satisfies both FAR limits. "
            "Training cannot select a compliant checkpoint. "
            "Inspect the validation data and model."
        )

    return best


# --------------------------------------------------
# ENROLLMENT VALIDATION SUMMARY
# --------------------------------------------------

def print_enrollment_results(data, selected):

    print("\nENROLLMENT-LEVEL VALIDATION")
    print("-" * 45)

    print(
        "Threshold:",
        f"{selected['threshold']:.8f}"
    )

    print(
        "Genuine acceptance:",
        f"{selected['genuine_acceptance'] * 100:.2f}%"
    )

    print(
        "Impostor FAR:",
        f"{selected['impostor_far'] * 100:.2f}%"
    )

    print(
        "Forgery FAR:",
        f"{selected['forgery_far'] * 100:.2f}%"
    )

    print(
        "Balanced accuracy:",
        f"{selected['balanced_accuracy'] * 100:.2f}%"
    )

    print("\nQuery counts:")
    print(data["query_type"].value_counts())


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

best_score = None
best_epoch = None
best_threshold = None

epochs_without_improvement = 0
history = []

best_validation_data = None

for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch()

    pair_validation_loss = validate_pair_loss()

    # This is the main enrollment-level validation.
    enrollment_data = build_enrollment_validation()

    selected = select_enrollment_threshold(
        enrollment_data
    )

    scheduler.step(pair_validation_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    current_score = selected["score"]

    print("\n" + "=" * 55)
    print(f"EPOCH {epoch}/{EPOCHS}")
    print("=" * 55)

    print(f"Training loss: {train_loss:.6f}")
    print(f"Pair validation loss: {pair_validation_loss:.6f}")
    print(f"Learning rate: {current_lr:.8f}")

    print_enrollment_results(
        enrollment_data,
        selected
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "pair_validation_loss": pair_validation_loss,
        "learning_rate": current_lr,
        "threshold": selected["threshold"],
        "genuine_acceptance": selected["genuine_acceptance"],
        "impostor_far": selected["impostor_far"],
        "forgery_far": selected["forgery_far"],
        "balanced_accuracy": selected["balanced_accuracy"]
    })

    if best_score is None or current_score > best_score:

        best_score = current_score
        best_epoch = epoch
        best_threshold = selected["threshold"]

        best_validation_data = enrollment_data.copy()

        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "threshold": best_threshold,
            "validation_genuine_acceptance": (
                selected["genuine_acceptance"]
            ),
            "validation_impostor_far": (
                selected["impostor_far"]
            ),
            "validation_forgery_far": (
                selected["forgery_far"]
            ),
            "validation_balanced_accuracy": (
                selected["balanced_accuracy"]
            ),
            "margin": MARGIN,
            "seed": SEED,
            "enrollment_count": ENROLLMENT_COUNT,
            "target_impostor_far": TARGET_IMPOSTOR_FAR,
            "target_forgery_far": TARGET_FORGERY_FAR
        }, MODEL_PATH)

        with open(
            THRESHOLD_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump({
                "threshold": best_threshold,
                "enrollment_count": ENROLLMENT_COUNT,
                "target_impostor_far": TARGET_IMPOSTOR_FAR,
                "target_forgery_far": TARGET_FORGERY_FAR,
                "validation_genuine_acceptance": (
                    selected["genuine_acceptance"]
                ),
                "validation_impostor_far": (
                    selected["impostor_far"]
                ),
                "validation_forgery_far": (
                    selected["forgery_far"]
                ),
                "validation_balanced_accuracy": (
                    selected["balanced_accuracy"]
                ),
                "best_epoch": epoch
            }, file, indent=4)

        print("\nBEST V2 MODEL SAVED!")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEARLY STOPPING ACTIVATED.")
        break


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)

if best_validation_data is not None:

    best_validation_data.to_csv(
        VALIDATION_RESULTS_PATH,
        index=False
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("VERSION 2 TRAINING COMPLETED")
print("=" * 60)

print("Best epoch:", best_epoch)
print("Best genuine acceptance:", best_score)
print("Best threshold:", best_threshold)

print("\nNew model:", MODEL_PATH)
print("New threshold:", THRESHOLD_PATH)
print("Training history:", HISTORY_PATH)
print("Validation results:", VALIDATION_RESULTS_PATH)

print("\nOriginal model was NOT overwritten.")
print("Test writers were NOT used for model selection.")