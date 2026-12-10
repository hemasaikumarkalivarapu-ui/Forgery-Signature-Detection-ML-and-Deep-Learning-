import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from models.siamese_cnn import SiameseNetwork

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = ROOT / "models" / "best_siamese_model.pth"

PAIR_DIR = ROOT / "dataset/processed/pairs"

OUTPUT_DIR = ROOT / "reports/tables"

GRAPH_DIR = ROOT / "reports/graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
IMAGE_SIZE = 224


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
# WRITER DATASET
# ==========================================

class WriterDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        required = [
            "image1",
            "image2",
            "writer_id",
            "pair_label"
        ]

        if not all(
            col in self.data.columns
            for col in required
        ):
            raise ValueError(
                "Required columns missing from pair CSV"
            )

        self.data = self.data.dropna(
            subset=required
        ).reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        path1 = ROOT / row["image1"]
        path2 = ROOT / row["image2"]

        with Image.open(path1) as image:
            image1 = image.convert("L")

        with Image.open(path2) as image:
            image2 = image.convert("L")

        image1 = transform(image1)
        image2 = transform(image2)

        label = int(row["pair_label"])
        writer_id = str(row["writer_id"])

        return image1, image2, label, writer_id


# ==========================================
# LOAD MODEL
# ==========================================

print("\n======================================")
print("SIGNATURE FORGERY DETECTION")
print("WRITER-WISE DISTANCE ANALYSIS")
print("======================================")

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

print("\nDevice:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Selected threshold:", threshold)


# ==========================================
# WRITER-WISE EVALUATION
# ==========================================

def evaluate_split(split_name, csv_file):

    print(f"\n========== {split_name.upper()} ==========")

    dataset = WriterDataset(csv_file)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    records = []

    with torch.no_grad():

        for image1, image2, labels, writer_ids in loader:

            image1 = image1.to(DEVICE)
            image2 = image2.to(DEVICE)

            _, _, distances = model(image1, image2)

            distances = distances.flatten().cpu().numpy()

            labels = labels.numpy()

            for i in range(len(labels)):

                actual = int(labels[i])

                predicted = int(
                    distances[i] <= threshold
                )

                records.append({

                    "split": split_name,

                    "writer_id": writer_ids[i],

                    "actual_label": actual,

                    "predicted_label": predicted,

                    "distance": float(distances[i]),

                    "correct": int(
                        actual == predicted
                    )

                })

    results = pd.DataFrame(records)

    print("Total pairs:", len(results))

    print("Unique writers:", results["writer_id"].nunique())

    return results


# ==========================================
# LOAD VALIDATION AND TEST RESULTS
# ==========================================

validation_results = evaluate_split(
    "validation",
    PAIR_DIR / "validation_pairs.csv"
)

test_results = evaluate_split(
    "test",
    PAIR_DIR / "test_pairs.csv"
)

all_results = pd.concat(
    [validation_results, test_results],
    ignore_index=True
)


# ==========================================
# WRITER-WISE METRICS
# ==========================================

def calculate_writer_metrics(group):

    labels = group["actual_label"].values

    predictions = group["predicted_label"].values

    distances = group["distance"].values

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = np.mean(
        predictions == labels
    ) * 100

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    far = (
        fp / (fp + tn)
        if fp + tn else 0
    )

    frr = (
        fn / (fn + tp)
        if fn + tp else 0
    )

    genuine = distances[labels == 1]

    forged = distances[labels == 0]

    return pd.Series({

        "total_pairs": len(group),

        "genuine_pairs": len(genuine),

        "forged_pairs": len(forged),

        "genuine_mean": (
            genuine.mean()
            if len(genuine) else np.nan
        ),

        "forged_mean": (
            forged.mean()
            if len(forged) else np.nan
        ),

        "genuine_max": (
            genuine.max()
            if len(genuine) else np.nan
        ),

        "forged_min": (
            forged.min()
            if len(forged) else np.nan
        ),

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "FAR": far * 100,

        "FRR": frr * 100

    })


# ==========================================
# GENERATE WRITER REPORTS
# ==========================================

writer_reports = []

for split_name in ["validation", "test"]:

    split_data = all_results[
        all_results["split"] == split_name
    ]

    report = (
        split_data
        .groupby("writer_id")
        .apply(
            calculate_writer_metrics,
            include_groups=False
        )
        .reset_index()
    )

    report.insert(
        0,
        "split",
        split_name
    )

    writer_reports.append(report)


writer_summary = pd.concat(
    writer_reports,
    ignore_index=True
)


# ==========================================
# SAVE CSV REPORTS
# ==========================================

all_results.to_csv(
    OUTPUT_DIR / "writer_distance_records.csv",
    index=False
)

writer_summary.to_csv(
    OUTPUT_DIR / "writer_performance_summary.csv",
    index=False
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== WRITER PERFORMANCE ==========")

print(
    writer_summary.to_string(index=False)
)


# ==========================================
# IDENTIFY DIFFICULT WRITERS
# ==========================================

print("\n========== DIFFICULT WRITERS ==========")

for split_name in ["validation", "test"]:

    split_report = writer_summary[
        writer_summary["split"] == split_name
    ]

    difficult = split_report.sort_values(
        by="accuracy",
        ascending=True
    )

    print(f"\n{split_name.upper()}:")

    print(
        difficult[
            ["writer_id", "accuracy", "FAR", "FRR"]
        ].head(5).to_string(index=False)
    )


# ==========================================
# WRITER ACCURACY GRAPH
# ==========================================

for split_name in ["validation", "test"]:

    data = writer_summary[
        writer_summary["split"] == split_name
    ].copy()

    plt.figure(figsize=(12, 6))

    plt.bar(
        data["writer_id"],
        data["accuracy"]
    )

    plt.axhline(
        100,
        linestyle="--",
        label="100% Accuracy"
    )

    plt.xlabel("Writer ID")
    plt.ylabel("Accuracy (%)")

    plt.title(
        f"Writer-wise Accuracy - {split_name.title()}"
    )

    plt.xticks(rotation=45)

    plt.ylim(0, 105)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / f"writer_accuracy_{split_name}.png",
        dpi=300
    )

    plt.close()


# ==========================================
# GENUINE VS FORGED DISTANCE GRAPH
# ==========================================

for split_name in ["validation", "test"]:

    data = all_results[
        all_results["split"] == split_name
    ]

    genuine = data[
        data["actual_label"] == 1
    ]["distance"]

    forged = data[
        data["actual_label"] == 0
    ]["distance"]

    plt.figure(figsize=(9, 6))

    plt.boxplot(
        [genuine, forged],
        tick_labels=[
            "Genuine",
            "Forged"
        ]
    )

    plt.axhline(
        threshold,
        linestyle="--",
        label="Selected Threshold"
    )

    plt.ylabel("Euclidean Distance")

    plt.title(
        f"Genuine vs Forged Distances - {split_name.title()}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / f"writer_distance_{split_name}.png",
        dpi=300
    )

    plt.close()


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n======================================")
print("WRITER-WISE ANALYSIS COMPLETED")
print("======================================")

print("\nGenerated CSV files:")

print(
    OUTPUT_DIR / "writer_distance_records.csv"
)

print(
    OUTPUT_DIR / "writer_performance_summary.csv"
)

print("\nGenerated graphs:")

print(
    GRAPH_DIR / "writer_accuracy_validation.png"
)

print(
    GRAPH_DIR / "writer_accuracy_test.png"
)

print(
    GRAPH_DIR / "writer_distance_validation.png"
)

print(
    GRAPH_DIR / "writer_distance_test.png"
)

print("\nANALYSIS COMPLETED SUCCESSFULLY!")