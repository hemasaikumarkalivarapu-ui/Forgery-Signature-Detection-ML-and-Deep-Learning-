import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from torchvision import transforms

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from models.siamese_cnn import SiameseNetwork


PAIR_FILE = ROOT / "dataset/processed/pairs/test_pairs.csv"

MODEL_FILE = ROOT / "models/best_siamese_model.pth"

REPORT_DIR = ROOT / "reports"

TABLE_DIR = REPORT_DIR / "tables"

GRAPH_DIR = REPORT_DIR / "graphs"

IMAGE_SIZE = 224

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TABLE_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )

])


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\n========================================")
print("SIGNATURE FORGERY DETECTION")
print("EMBEDDING SPACE INVESTIGATION")
print("========================================")

print("\nDevice:", DEVICE)

print("\nLoading trained checkpoint...")

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)

model = SiameseNetwork().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

THRESHOLD = checkpoint["threshold"]

print("Checkpoint epoch:", checkpoint["epoch"])

print("Selected threshold:", THRESHOLD)

print("Model loaded successfully!")


# ==========================================
# LOAD TEST PAIRS
# ==========================================

df = pd.read_csv(PAIR_FILE)

required = [
    "image1",
    "image2",
    "writer_id",
    "pair_label"
]

if not all(col in df.columns for col in required):
    raise ValueError("Invalid test pair CSV columns")

print("\nTotal test pairs:", len(df))

print("Unique writers:", df["writer_id"].nunique())


# ==========================================
# COLLECT UNIQUE SIGNATURE IMAGES
# ==========================================

image_records = {}

for _, row in df.iterrows():

    writer_id = int(row["writer_id"])

    for column in ["image1", "image2"]:

        image_path = str(row[column])

        if image_path not in image_records:

            parts = Path(image_path).parts

            if "genuine" in parts:
                category = "genuine"

            elif "forged" in parts:
                category = "forged"

            else:
                raise ValueError(
                    f"Cannot identify signature category: {image_path}"
                )

            image_records[image_path] = {

                "path": image_path,

                "writer_id": writer_id,

                "category": category

            }


images = list(image_records.values())

print("\nUnique signature images:", len(images))


# ==========================================
# EXTRACT EMBEDDINGS
# ==========================================

print("\nExtracting signature embeddings...")

embedding_records = []

for start in range(0, len(images), BATCH_SIZE):

    batch_records = images[
        start:start + BATCH_SIZE
    ]

    batch_images = []

    for record in batch_records:

        path = ROOT / record["path"]

        with Image.open(path) as image:

            image = image.convert("L")

            tensor = transform(image)

            batch_images.append(tensor)

    batch = torch.stack(batch_images).to(DEVICE)

    with torch.no_grad():

        embeddings = model.cnn(batch)

    embeddings = embeddings.cpu().numpy()

    for record, embedding in zip(
        batch_records,
        embeddings
    ):

        result = {

            "image": record["path"],

            "writer_id": record["writer_id"],

            "category": record["category"]

        }

        for i, value in enumerate(embedding):

            result[f"embedding_{i + 1}"] = float(value)

        embedding_records.append(result)


embedding_df = pd.DataFrame(embedding_records)

embedding_df.to_csv(
    TABLE_DIR / "embedding_image_records.csv",
    index=False
)

print("Embedding extraction completed!")

print("Embedding dimensions:", 256)


# ==========================================
# CREATE EMBEDDING LOOKUP
# ==========================================

embedding_lookup = {

    record["image"]: np.array([

        record[f"embedding_{i + 1}"]

        for i in range(256)

    ])

    for record in embedding_records

}


# ==========================================
# CALCULATE PAIR DISTANCES
# ==========================================

print("\nCalculating embedding distances...")

pair_results = []

for _, row in df.iterrows():

    emb1 = embedding_lookup[str(row["image1"])]

    emb2 = embedding_lookup[str(row["image2"])]

    distance = np.linalg.norm(emb1 - emb2)

    label = int(row["pair_label"])

    prediction = int(distance <= THRESHOLD)

    result = {

        "writer_id": int(row["writer_id"]),

        "image1": row["image1"],

        "image2": row["image2"],

        "pair_label": label,

        "distance": float(distance),

        "threshold": float(THRESHOLD),

        "prediction": prediction,

        "correct": int(prediction == label)

    }

    pair_results.append(result)


pair_df = pd.DataFrame(pair_results)

pair_df.to_csv(
    TABLE_DIR / "embedding_pair_distances.csv",
    index=False
)


# ==========================================
# OVERALL PERFORMANCE
# ==========================================

genuine = pair_df[
    pair_df["pair_label"] == 1
]

forged = pair_df[
    pair_df["pair_label"] == 0
]

false_accepts = forged[
    forged["prediction"] == 1
]

false_rejects = genuine[
    genuine["prediction"] == 0
]

print("\n========== OVERALL RESULTS ==========")

print("Total pairs:", len(pair_df))

print("Genuine pairs:", len(genuine))

print("Forged pairs:", len(forged))

print("False acceptances:", len(false_accepts))

print("False rejections:", len(false_rejects))

print(
    "False Acceptance Rate:",
    round(len(false_accepts) / len(forged) * 100, 2),
    "%"
)

print(
    "False Rejection Rate:",
    round(len(false_rejects) / len(genuine) * 100, 2),
    "%"
)


# ==========================================
# WRITER-WISE ANALYSIS
# ==========================================

writer_results = []

for writer_id, group in pair_df.groupby("writer_id"):

    genuine_group = group[
        group["pair_label"] == 1
    ]

    forged_group = group[
        group["pair_label"] == 0
    ]

    accepted_forged = forged_group[
        forged_group["prediction"] == 1
    ]

    writer_results.append({

        "writer_id": writer_id,

        "genuine_mean": genuine_group["distance"].mean(),

        "genuine_min": genuine_group["distance"].min(),

        "genuine_max": genuine_group["distance"].max(),

        "forged_mean": forged_group["distance"].mean(),

        "forged_min": forged_group["distance"].min(),

        "forged_max": forged_group["distance"].max(),

        "false_acceptances": len(accepted_forged),

        "total_forged": len(forged_group)

    })


writer_df = pd.DataFrame(writer_results)

writer_df.to_csv(
    TABLE_DIR / "embedding_writer_summary.csv",
    index=False
)

print("\n========== WRITER-WISE ANALYSIS ==========")

print(
    writer_df.to_string(index=False)
)


# ==========================================
# INVESTIGATE WRITERS 7 AND 9
# ==========================================

print("\n========== DIFFICULT WRITERS ==========")

for writer_id in [7, 9]:

    subset = pair_df[
        pair_df["writer_id"] == writer_id
    ]

    print(f"\nWRITER ID: {writer_id}")

    print(
        subset[
            [
                "image1",
                "image2",
                "pair_label",
                "distance",
                "prediction"
            ]
        ].to_string(index=False)
    )


# ==========================================
# PCA EMBEDDING VISUALIZATION
# ==========================================

print("\nGenerating PCA visualization...")

X = np.array([

    embedding_lookup[record["path"]]

    for record in images

])

X_centered = X - X.mean(axis=0)

U, S, VT = np.linalg.svd(
    X_centered,
    full_matrices=False
)

pca_coordinates = X_centered @ VT[:2].T

categories = [
    record["category"]
    for record in images
]

plt.figure(figsize=(10, 7))

for category in ["genuine", "forged"]:

    mask = np.array(categories) == category

    plt.scatter(
        pca_coordinates[mask, 0],
        pca_coordinates[mask, 1],
        label=category,
        alpha=0.7
    )

plt.title("Signature Embedding Space - PCA")

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "embedding_pca_category.png",
    dpi=300
)

plt.close()


# ==========================================
# DISTANCE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    genuine["distance"],
    bins=30,
    alpha=0.7,
    label="Genuine"
)

plt.hist(
    forged["distance"],
    bins=30,
    alpha=0.7,
    label="Forged"
)

plt.axvline(
    THRESHOLD,
    linestyle="--",
    label="Selected Threshold"
)

plt.title("Genuine vs Forged Embedding Distances")

plt.xlabel("Euclidean Distance")

plt.ylabel("Frequency")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "embedding_distance_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# FINAL REPORT
# ==========================================

print("\n========================================")

print("EMBEDDING SPACE INVESTIGATION COMPLETED")

print("========================================")

print("\nGenerated CSV files:")

print(
    TABLE_DIR / "embedding_image_records.csv"
)

print(
    TABLE_DIR / "embedding_pair_distances.csv"
)

print(
    TABLE_DIR / "embedding_writer_summary.csv"
)

print("\nGenerated graphs:")

print(
    GRAPH_DIR / "embedding_pca_category.png"
)

print(
    GRAPH_DIR / "embedding_distance_distribution.png"
)

print("\nMODEL AND DATASET REMAIN UNMODIFIED.")

print("\nINVESTIGATION COMPLETED SUCCESSFULLY!")