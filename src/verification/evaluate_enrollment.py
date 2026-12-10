
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.siamese_cnn import SiameseNetwork

METADATA_PATH = ROOT / "dataset/processed/metadata.csv"
SPLIT_PATH = ROOT / "dataset/processed/splits/writer_split.csv"

MODEL_PATH = ROOT / "models/writer_aware_siamese_model.pth"

REPORT_DIR = ROOT / "reports/writer_aware"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_PATH = REPORT_DIR / "decision_threshold.json"

ENROLLMENT_COUNT = 8
BATCH_SIZE = 64
SEED = 42

# Updated calibration targets
TARGET_IMPOSTOR_FAR = 0.05
TARGET_FORGERY_FAR = 0.05

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================================================
# 2. IMAGE TRANSFORMATION
# Must match app.py exactly
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# =========================================================
# 3. LOAD MODEL
# =========================================================

def load_model():

    print("\n" + "=" * 55)
    print("LOADING WRITER-AWARE SIAMESE MODEL")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = SiameseNetwork().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Model loaded successfully.")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return model


# =========================================================
# 4. LOAD DATASET
# =========================================================

def load_dataset():

    print("\nLOADING DATASET")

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
            "metadata.csv must contain filename, category, writer_id."
        )

    if not required_splits.issubset(splits.columns):
        raise ValueError(
            "writer_split.csv must contain writer_id and split."
        )

    metadata["writer_id"] = metadata["writer_id"].astype(str)
    splits["writer_id"] = splits["writer_id"].astype(str)

    metadata["category"] = (
        metadata["category"].astype(str).str.lower().str.strip()
    )

    splits["split"] = (
        splits["split"].astype(str).str.lower().str.strip()
    )

    valid_categories = {"genuine", "forged"}

    if not set(metadata["category"].unique()).issubset(
        valid_categories
    ):
        raise ValueError(
            f"Unexpected categories: {metadata['category'].unique()}"
        )

    metadata["image_path"] = metadata.apply(
        lambda row: (
            ROOT
            / "dataset/processed/grayscale"
            / row["category"]
            / row["filename"]
        ),
        axis=1,
    )

    missing = metadata.loc[
        ~metadata["image_path"].map(lambda path: path.is_file()),
        "image_path",
    ]

    if not missing.empty:
        raise FileNotFoundError(
            f"Missing image: {missing.iloc[0]}"
        )

    # Ensure every metadata writer has a split.
    known_writers = set(splits["writer_id"])
    metadata_writers = set(metadata["writer_id"])

    missing_writers = metadata_writers - known_writers

    if missing_writers:
        raise ValueError(
            f"Writers missing from writer_split.csv: "
            f"{sorted(missing_writers)}"
        )

    print("Total signatures:", len(metadata))
    print("Total writers:", metadata["writer_id"].nunique())

    print("\nCategory distribution:")
    print(metadata["category"].value_counts())

    print("\nWriter split distribution:")
    print(splits["split"].value_counts())

    return metadata, splits


# =========================================================
# 5. EXTRACT EMBEDDINGS
# =========================================================

def extract_embeddings(model, metadata):

    print("\nEXTRACTING SIGNATURE EMBEDDINGS")

    embedding_cache = {}
    image_paths = metadata["image_path"].tolist()

    with torch.no_grad():

        for start in range(0, len(image_paths), BATCH_SIZE):

            batch_paths = image_paths[
                start:start + BATCH_SIZE
            ]

            images_list = []

            for path in batch_paths:
                with Image.open(path) as image:
                    image = image.convert("L")
                    images_list.append(transform(image))

            images = torch.stack(images_list).to(DEVICE)

            embeddings = model.cnn(images)
            embeddings = embeddings.cpu().numpy()

            for path, embedding in zip(batch_paths, embeddings):
                embedding_cache[str(path)] = embedding

            processed = min(
                start + BATCH_SIZE,
                len(image_paths)
            )

            print(
                f"Processed {processed}/{len(image_paths)} signatures",
                end="\r",
            )

    print("\nEmbeddings extracted:", len(embedding_cache))

    return embedding_cache


# =========================================================
# 6. DISTANCE CALCULATION
# Must match app.py
# =========================================================

def calculate_distance(query_embedding, reference_embeddings):

    distances = np.linalg.norm(
        reference_embeddings - query_embedding,
        axis=1,
    )

    return float(np.mean(distances))


# =========================================================
# 7. BUILD ENROLLMENT EVALUATION DATA
# =========================================================

def build_evaluation_data(
    split_name,
    metadata,
    splits,
    embedding_cache,
):

    print(f"\nBUILDING {split_name.upper()} ENROLLMENT DATA")

    writer_ids = splits.loc[
        splits["split"] == split_name.lower(),
        "writer_id",
    ].tolist()

    if not writer_ids:
        raise ValueError(
            f"No writers found for split: {split_name}"
        )

    writer_data = {}

    for writer_id in writer_ids:

        group = metadata[
            metadata["writer_id"] == writer_id
        ]

        genuine = sorted(
            group.loc[
                group["category"] == "genuine",
                "image_path",
            ].tolist(),
            key=str,
        )

        forged = sorted(
            group.loc[
                group["category"] == "forged",
                "image_path",
            ].tolist(),
            key=str,
        )

        if len(genuine) <= ENROLLMENT_COUNT:
            raise ValueError(
                f"Writer {writer_id} needs more than "
                f"{ENROLLMENT_COUNT} genuine signatures."
            )

        if not forged:
            raise ValueError(
                f"No forged signatures for writer {writer_id}."
            )

        try:
            writer_seed = SEED + int(writer_id)
        except ValueError:
            writer_seed = SEED + sum(
                ord(char) for char in writer_id
            )

        rng = np.random.default_rng(writer_seed)
        indices = rng.permutation(len(genuine))

        reference_paths = [
            genuine[i]
            for i in indices[:ENROLLMENT_COUNT]
        ]

        genuine_query_paths = [
            genuine[i]
            for i in indices[ENROLLMENT_COUNT:]
        ]

        writer_data[writer_id] = {
            "references": reference_paths,
            "genuine": genuine_query_paths,
            "forged": forged,
        }

    records = []

    for claimed_writer, data in writer_data.items():

        reference_embeddings = np.stack([
            embedding_cache[str(path)]
            for path in data["references"]
        ])

        # Genuine queries from the claimed writer.
        for path in data["genuine"]:

            query = embedding_cache[str(path)]

            distance = calculate_distance(
                query,
                reference_embeddings,
            )

            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "genuine",
                "distance": distance,
                "label": 1,
            })

        # Skilled forgeries of the claimed writer.
        for path in data["forged"]:

            query = embedding_cache[str(path)]

            distance = calculate_distance(
                query,
                reference_embeddings,
            )

            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "forged",
                "distance": distance,
                "label": 0,
            })

        # Genuine signatures belonging to other writers.
        for actual_writer, other_data in writer_data.items():

            if actual_writer == claimed_writer:
                continue

            for path in other_data["genuine"]:

                query = embedding_cache[str(path)]

                distance = calculate_distance(
                    query,
                    reference_embeddings,
                )

                records.append({
                    "claimed_writer": claimed_writer,
                    "actual_writer": actual_writer,
                    "query_type": "impostor",
                    "distance": distance,
                    "label": 0,
                })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError("No evaluation samples were created.")

    print("\nQuery distribution:")
    print(result["query_type"].value_counts())

    return result


# =========================================================
# 8. THRESHOLD CALIBRATION
# =========================================================

def calibrate_threshold(validation_data):

    print("\nCALIBRATING DECISION THRESHOLD")

    impostor = validation_data.loc[
        validation_data["query_type"] == "impostor",
        "distance",
    ].to_numpy(dtype=np.float64)

    forged = validation_data.loc[
        validation_data["query_type"] == "forged",
        "distance",
    ].to_numpy(dtype=np.float64)

    genuine = validation_data.loc[
        validation_data["query_type"] == "genuine",
        "distance",
    ].to_numpy(dtype=np.float64)

    if min(len(impostor), len(forged), len(genuine)) == 0:
        raise ValueError(
            "Calibration requires genuine, forged and impostor samples."
        )

    all_distances = np.concatenate([
        impostor, forged, genuine
    ])

    if not np.all(np.isfinite(all_distances)):
        raise ValueError("Invalid distances found.")

    unique_distances = np.unique(all_distances)

    # Include every possible classification boundary.
    candidates = np.concatenate([
        np.array([0.0]),
        np.nextafter(unique_distances, np.inf),
    ])

    best = None

    for threshold in candidates:

        impostor_far = float(
            np.mean(impostor < threshold)
        )

        forgery_far = float(
            np.mean(forged < threshold)
        )

        genuine_acceptance = float(
            np.mean(genuine < threshold)
        )

        genuine_frr = 1.0 - genuine_acceptance

        if impostor_far > TARGET_IMPOSTOR_FAR:
            continue

        if forgery_far > TARGET_FORGERY_FAR:
            continue

        candidate = {
            "threshold": float(threshold),
            "impostor_far": impostor_far,
            "forgery_far": forgery_far,
            "genuine_frr": genuine_frr,
            "genuine_acceptance": genuine_acceptance,
        }

        if best is None:
            best = candidate
            continue

        # Prefer the threshold accepting the most genuine signatures.
        if candidate["genuine_acceptance"] > best["genuine_acceptance"]:
            best = candidate

        elif np.isclose(
            candidate["genuine_acceptance"],
            best["genuine_acceptance"],
        ):

            current_error = (
                candidate["impostor_far"]
                + candidate["forgery_far"]
            )

            best_error = (
                best["impostor_far"]
                + best["forgery_far"]
            )

            if current_error < best_error:
                best = candidate

    if best is None:
        raise RuntimeError(
            "No threshold satisfies both 5% false-accept targets. "
            "The model does not currently meet the calibration limits."
        )

    best["target_impostor_far"] = TARGET_IMPOSTOR_FAR
    best["target_forgery_far"] = TARGET_FORGERY_FAR
    best["enrollment_count"] = ENROLLMENT_COUNT
    best["calibration_method"] = (
        "maximum_genuine_acceptance_under_5_percent_far_constraints"
    )

    return best


# =========================================================
# 9. EVALUATE TEST DATA
# =========================================================

def evaluate(data, threshold, split_name):

    labels = data["label"].to_numpy(dtype=int)
    distances = data["distance"].to_numpy(dtype=float)

    predictions = (
        distances < threshold
    ).astype(int)

    accuracy = accuracy_score(labels, predictions)

    balanced_accuracy = balanced_accuracy_score(
        labels,
        predictions,
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0

    auc = roc_auc_score(labels, -distances)

    print("\n" + "=" * 55)
    print(f"{split_name.upper()} RESULTS")
    print("=" * 55)

    print(f"Threshold:          {threshold:.8f}")
    print(f"Accuracy:           {accuracy * 100:.2f}%")
    print(f"Balanced Accuracy:  {balanced_accuracy * 100:.2f}%")
    print(f"Overall FAR:        {far * 100:.2f}%")
    print(f"Overall FRR:        {frr * 100:.2f}%")
    print(f"ROC-AUC:            {auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            predictions,
            target_names=["Negative", "Genuine"],
            zero_division=0,
        )
    )

    print("\nSeparate Query Error Rates:")

    for query_type, group in data.groupby("query_type"):

        group_predictions = (
            group["distance"].to_numpy() < threshold
        ).astype(int)

        if query_type == "genuine":
            error_rate = np.mean(group_predictions == 0)
        else:
            error_rate = np.mean(group_predictions == 1)

        print(
            f"{query_type}: {error_rate * 100:.2f}% "
            f"({len(group)} samples)"
        )

    output = data.copy()
    output["prediction"] = predictions
    output["decision"] = np.where(
        predictions == 1,
        "MATCH",
        "REJECT",
    )

    output_path = (
        REPORT_DIR / f"{split_name}_enrollment_results.csv"
    )

    output.to_csv(output_path, index=False)

    print("\nResults saved:", output_path)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "far": float(far),
        "frr": float(frr),
        "roc_auc": float(auc),
    }


# =========================================================
# 10. MAIN
# =========================================================

def main():

    print("\n" + "=" * 55)
    print("SIGNATURE ENROLLMENT EVALUATION")
    print("=" * 55)

    print("Enrollment references:", ENROLLMENT_COUNT)
    print("Target impostor FAR:", TARGET_IMPOSTOR_FAR)
    print("Target forgery FAR:", TARGET_FORGERY_FAR)

    model = load_model()

    metadata, splits = load_dataset()

    embedding_cache = extract_embeddings(
        model,
        metadata,
    )

    # Validation data is used for calibration only.
    validation_data = build_evaluation_data(
        "validation",
        metadata,
        splits,
        embedding_cache,
    )

    validation_path = (
        REPORT_DIR / "validation_enrollment_results.csv"
    )

    validation_data.to_csv(validation_path, index=False)

    calibration = calibrate_threshold(validation_data)

    threshold = calibration["threshold"]

    print("\n" + "=" * 55)
    print("CALIBRATED VALIDATION THRESHOLD")
    print("=" * 55)

    print(f"Threshold: {threshold:.8f}")
    print(
        f"Validation impostor FAR: "
        f"{calibration['impostor_far'] * 100:.2f}%"
    )
    print(
        f"Validation forgery FAR: "
        f"{calibration['forgery_far'] * 100:.2f}%"
    )
    print(
        f"Validation genuine FRR: "
        f"{calibration['genuine_frr'] * 100:.2f}%"
    )
    print(
        f"Validation genuine acceptance: "
        f"{calibration['genuine_acceptance'] * 100:.2f}%"
    )

    # Save threshold for app.py.
    with open(
        THRESHOLD_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(calibration, file, indent=4)

    print("\nThreshold saved:", THRESHOLD_PATH)

    # Test data is evaluated only after calibration.
    # It is never used to select the threshold.
    test_data = build_evaluation_data(
        "test",
        metadata,
        splits,
        embedding_cache,
    )

    evaluate(
        test_data,
        threshold,
        "test",
    )

    print("\n" + "=" * 55)
    print("EVALUATION COMPLETED")
    print("=" * 55)

    print("Model checkpoint remains unchanged.")
    print("Enrollment database remains unchanged.")
    print("Selected threshold:", threshold)
    print("Threshold file:", THRESHOLD_PATH)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nERROR:", error)
        raise
