import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.contrastive_loss import ContrastiveLoss
from src.models.siamese_cnn import SiameseNetwork

OUT_DIR = ROOT / "reports/final_report"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_figures():
    # 1. Accuracy Comparison (V1, V2, V3, V4)
    versions = ["V1\n(CNN)", "V2\n(CNN+Val)", "V3\n(ResNet18)", "V4\n(ResNet34+TTA)"]
    overall_acc = [94.14, 93.36, 96.23, 98.23]
    gen_acc = [76.14, 75.00, 96.02, 94.89]
    forg_rej = [100.00, 100.00, 98.11, 96.21]
    imp_rej = [95.06, 94.20, 95.97, 98.86]

    x = np.arange(len(versions))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - 1.5 * w, overall_acc, w, label="Overall Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x - 0.5 * w, gen_acc, w, label="Genuine Acceptance (%)", color="#16a34a")
    b3 = ax.bar(x + 0.5 * w, forg_rej, w, label="Forged Rejection (%)", color="#dc2626")
    b4 = ax.bar(x + 1.5 * w, imp_rej, w, label="Impostor Rejection (%)", color="#9333ea")

    ax.set_ylim(65, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(versions)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Model Accuracy Progression on 11 Unseen CEDAR Test Writers (2,200 Queries)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Confusion Matrices (V3 & V4 on Unseen Test Set)
    v3_df = pd.read_csv(ROOT / "reports/writer_aware/test_enrollment_results_v3.csv")
    v4_df = pd.read_csv(ROOT / "reports/writer_aware/test_enrollment_results_v4.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, df, title in [
        (axes[0], v3_df, "V3 ResNet-18 (Acc: 96.23%, AUC: 0.9927)"),
        (axes[1], v4_df, "V4 ResNet-34 + TTA (Acc: 98.23%, AUC: 0.9974)"),
    ]:
        cm = confusion_matrix(df["label"], df["prediction"], labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Forged/Imp", "Pred: Genuine"])
        ax.set_yticklabels(["Actual: Forged/Imp", "Actual: Genuine"])
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 3. Training vs Validation Plot & 4. Error vs Loss Plot (from training_history_v2.csv)
    hist_v2 = pd.read_csv(ROOT / "reports/writer_aware/training_history_v2.csv")
    epochs = hist_v2["epoch"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(epochs, hist_v2["train_loss"], marker="o", label="Training Loss (Contrastive)", color="#2563eb")
    ax.plot(epochs, hist_v2["pair_validation_loss"], marker="s", label="Validation Loss (Unseen Writers)", color="#dc2626")
    ax.axvline(1, color="#16a34a", linestyle="--", label="Best Checkpoint (Epoch 1)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Contrastive Loss")
    ax.set_title("Training vs. Validation Loss (V2 Custom CNN — Overfitting After Epoch 1)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_vs_validation.png", dpi=180)
    plt.close(fig)

    val_error = (1.0 - hist_v2["balanced_accuracy"]) * 100.0
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.plot(epochs, hist_v2["pair_validation_loss"], marker="o", color="#dc2626", label="Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss", color="#dc2626")
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_error, marker="^", color="#7c3aed", label="Validation Balanced Error (%)")
    ax2.set_ylabel("Validation Balanced Error (%)", color="#7c3aed")
    ax1.set_title("Validation Error Rate vs. Validation Loss Across Epochs (V2)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_vs_loss.png", dpi=180)
    plt.close(fig)
    print("Generated all 4 figures in", FIG_DIR)


def load_pair_tensors(csv_path, img_size, max_samples=600):
    df = pd.read_csv(csv_path).head(max_samples)
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    x1, x2, y = [], [], []
    for _, row in df.iterrows():
        with Image.open(ROOT / row["image1"]) as im1, Image.open(ROOT / row["image2"]) as im2:
            x1.append(tf(im1.convert("L")))
            x2.append(tf(im2.convert("L")))
            y.append(float(row["pair_label"]))
    return TensorDataset(torch.stack(x1), torch.stack(x2), torch.tensor(y, dtype=torch.float32))


def run_ablation_case(train_ds, val_ds, lr=1e-4, batch_size=16, epochs=4):
    torch.manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    model = SiameseNetwork().to(DEVICE)
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        for a, b, y in train_loader:
            a, b, y = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            _, _, d = model(a, b)
            loss = criterion(d, y)
            loss.backward()
            optimizer.step()

    model.eval()
    dists, labels = [], []
    val_loss = 0.0
    with torch.no_grad():
        for a, b, y in val_loader:
            a, b, y = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE)
            _, _, d = model(a, b)
            val_loss += criterion(d, y).item() * len(y)
            dists.extend(d.view(-1).cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())
    val_loss /= len(val_ds)
    dists = np.array(dists)
    labels = np.array(labels, dtype=int)
    auc = roc_auc_score(labels, -dists)
    best_acc = max(accuracy_score(labels, (dists < t).astype(int)) for t in np.linspace(0.05, 1.5, 40))
    return round(val_loss, 4), round(auc, 4), round(best_acc * 100, 2)


def run_parameter_ablation():
    train_csv = ROOT / "dataset/experimental/writer_aware_pairs/train_pairs.csv"
    val_csv = ROOT / "dataset/experimental/writer_aware_pairs/validation_pairs.csv"

    ds_cache = {}
    for sz in (112, 160, 224):
        ds_cache[sz] = (load_pair_tensors(train_csv, sz, 600), load_pair_tensors(val_csv, sz, 300))

    rows = []
    # 1. Learning rate variation (224x224, batch=16, epochs=4)
    for lr in (1e-3, 1e-4, 1e-5):
        vl, auc, acc = run_ablation_case(*ds_cache[224], lr=lr, batch_size=16, epochs=4)
        rows.append({"study": "Learning Rate", "value": f"{lr:.0e}", "val_loss": vl, "val_auc": auc, "val_acc_%": acc})

    # 2. Image size variation (lr=1e-4, batch=16, epochs=4)
    for sz in (112, 160, 224):
        vl, auc, acc = run_ablation_case(*ds_cache[sz], lr=1e-4, batch_size=16, epochs=4)
        rows.append({"study": "Image Size", "value": f"{sz}x{sz}", "val_loss": vl, "val_auc": auc, "val_acc_%": acc})

    # 3. Batch size variation (224x224, lr=1e-4, epochs=4)
    for bs in (8, 16, 32):
        vl, auc, acc = run_ablation_case(*ds_cache[224], lr=1e-4, batch_size=bs, epochs=4)
        rows.append({"study": "Batch Size", "value": str(bs), "val_loss": vl, "val_auc": auc, "val_acc_%": acc})

    # 4. Epoch count variation (224x224, lr=1e-4, batch=16)
    for ep in (1, 2, 4, 8):
        vl, auc, acc = run_ablation_case(*ds_cache[224], lr=1e-4, batch_size=16, epochs=ep)
        rows.append({"study": "Epochs", "value": str(ep), "val_loss": vl, "val_auc": auc, "val_acc_%": acc})

    ab_df = pd.DataFrame(rows)
    ab_df.to_csv(OUT_DIR / "parameter_ablation.csv", index=False)
    print("\nParameter Ablation Results:")
    print(ab_df.to_string(index=False))


if __name__ == "__main__":
    generate_figures()
    run_parameter_ablation()
