import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.siamese_resnet import SiameseResNet

METADATA_PATH = ROOT / "dataset/processed/metadata.csv"
SPLIT_PATH = ROOT / "dataset/processed/splits/writer_split.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/writer_aware"

MODEL_PATH = MODEL_DIR / "writer_aware_siamese_model_v3.pth"
THRESHOLD_PATH = REPORT_DIR / "decision_threshold_v3.json"
HISTORY_PATH = REPORT_DIR / "training_history_v3.csv"
VALIDATION_RESULTS_PATH = REPORT_DIR / "validation_enrollment_results_v3.csv"

EPOCHS = 35
PATIENCE = 12
BATCHES_PER_EPOCH = 30
WRITERS_PER_BATCH = 11
GENUINE_PER_WRITER = 8
FORGED_PER_WRITER = 8

TRIPLET_MARGIN = 0.35
BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-4
SEED = 42

ENROLLMENT_COUNT = 8
IMAGE_BATCH_SIZE = 64
TARGET_IMPOSTOR_FAR = 0.05
TARGET_FORGERY_FAR = 0.05

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

train_transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=7,
        translate=(0.05, 0.05),
        scale=(0.92, 1.08),
        fill=255,
    ),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def load_metadata():
    metadata = pd.read_csv(METADATA_PATH)
    splits = pd.read_csv(SPLIT_PATH)
    metadata["writer_id"] = metadata["writer_id"].astype(str)
    splits["writer_id"] = splits["writer_id"].astype(str)
    metadata["category"] = metadata["category"].astype(str).str.lower().str.strip()
    splits["split"] = splits["split"].astype(str).str.lower().str.strip()
    metadata["image_path"] = metadata.apply(
        lambda r: ROOT / "dataset/processed/grayscale" / r["category"] / r["filename"],
        axis=1,
    )
    return metadata, splits


def build_writer_index(metadata, split_writers):
    index = {}
    sub = metadata[metadata["writer_id"].isin(split_writers)]
    for wid, group in sub.groupby("writer_id"):
        index[wid] = {
            "genuine": sorted(group.loc[group["category"] == "genuine", "image_path"].tolist(), key=str),
            "forged": sorted(group.loc[group["category"] == "forged", "image_path"].tolist(), key=str),
        }
    return index


def sample_writer_batch(train_index, rng):
    writers = rng.choice(list(train_index.keys()), size=WRITERS_PER_BATCH, replace=False)
    imgs, writer_ids, is_genuine = [], [], []
    for w_idx, wid in enumerate(writers):
        gen_paths = rng.choice(train_index[wid]["genuine"], size=GENUINE_PER_WRITER, replace=False)
        forg_paths = rng.choice(train_index[wid]["forged"], size=FORGED_PER_WRITER, replace=False)
        for p in gen_paths:
            with Image.open(p) as im:
                imgs.append(train_transform(im.convert("L")))
            writer_ids.append(w_idx)
            is_genuine.append(1)
        for p in forg_paths:
            with Image.open(p) as im:
                imgs.append(train_transform(im.convert("L")))
            writer_ids.append(w_idx)
            is_genuine.append(0)
    return (
        torch.stack(imgs).to(device),
        torch.tensor(writer_ids, dtype=torch.long, device=device),
        torch.tensor(is_genuine, dtype=torch.bool, device=device),
    )


def batch_hard_signature_loss(embeddings, writer_ids, is_genuine, margin=TRIPLET_MARGIN):
    """Mine hardest genuine positive and hardest forgery/impostor negatives per genuine anchor."""
    dist_mat = torch.cdist(embeddings, embeddings, p=2)
    n = embeddings.size(0)
    diag_mask = ~torch.eye(n, dtype=torch.bool, device=embeddings.device)

    anchor_indices = torch.where(is_genuine)[0]
    losses = []

    for i in anchor_indices:
        same_writer = (writer_ids == writer_ids[i]) & diag_mask[i]
        pos_mask = same_writer & is_genuine
        forg_mask = same_writer & (~is_genuine)
        imp_mask = (writer_ids != writer_ids[i]) & is_genuine

        if not pos_mask.any():
            continue

        hardest_pos = dist_mat[i, pos_mask].max()

        neg_all_mask = forg_mask | (writer_ids != writer_ids[i])
        hardest_neg_all = dist_mat[i, neg_all_mask].min()
        loss_all = F.relu(hardest_pos - hardest_neg_all + margin)

        loss_parts = [loss_all]
        if forg_mask.any():
            hardest_forg = dist_mat[i, forg_mask].min()
            loss_parts.append(0.35 * F.relu(hardest_pos - hardest_forg + margin))
        if imp_mask.any():
            hardest_imp = dist_mat[i, imp_mask].min()
            loss_parts.append(0.35 * F.relu(hardest_pos - hardest_imp + margin))

        losses.append(sum(loss_parts))

    if not losses:
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
    return torch.stack(losses).mean()


def writer_seed(writer_id):
    digest = hashlib.sha256(f"{SEED}_{writer_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def centroid_distance(query, references):
    centroid = np.mean(references, axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    return float(np.linalg.norm(query - centroid))


def extract_split_embeddings(model, metadata, split_writers):
    sub = metadata[metadata["writer_id"].isin(split_writers)].copy()
    paths = sub["image_path"].tolist()
    cache = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(paths), IMAGE_BATCH_SIZE):
            bp = paths[start:start + IMAGE_BATCH_SIZE]
            imgs = torch.stack([eval_transform(Image.open(p).convert("L")) for p in bp]).to(device)
            embs = model.cnn(imgs).cpu().numpy()
            for p, e in zip(bp, embs):
                cache[str(p)] = e
    return sub, cache


def build_enrollment_validation(model, metadata, val_writers):
    val_meta, cache = extract_split_embeddings(model, metadata, val_writers)
    writer_sigs = {}
    for wid in sorted(val_meta["writer_id"].unique()):
        group = val_meta[val_meta["writer_id"] == wid]
        genuine = sorted(group.loc[group["category"] == "genuine", "image_path"].tolist(), key=str)
        forged = sorted(group.loc[group["category"] == "forged", "image_path"].tolist(), key=str)
        rng = np.random.default_rng(writer_seed(wid))
        perm = rng.permutation(len(genuine))
        writer_sigs[wid] = {
            "references": [genuine[i] for i in perm[:ENROLLMENT_COUNT]],
            "genuine_queries": [genuine[i] for i in perm[ENROLLMENT_COUNT:]],
            "forged_queries": forged,
        }

    records = []
    for claimed_writer, data in writer_sigs.items():
        refs = np.stack([cache[str(p)] for p in data["references"]])
        for p in data["genuine_queries"]:
            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "genuine",
                "distance": centroid_distance(cache[str(p)], refs),
                "label": 1,
            })
        for p in data["forged_queries"]:
            records.append({
                "claimed_writer": claimed_writer,
                "actual_writer": claimed_writer,
                "query_type": "forged",
                "distance": centroid_distance(cache[str(p)], refs),
                "label": 0,
            })
        for actual_writer, other in writer_sigs.items():
            if actual_writer == claimed_writer:
                continue
            for p in other["genuine_queries"]:
                records.append({
                    "claimed_writer": claimed_writer,
                    "actual_writer": actual_writer,
                    "query_type": "impostor",
                    "distance": centroid_distance(cache[str(p)], refs),
                    "label": 0,
                })
    return pd.DataFrame(records)


def select_enrollment_threshold(data):
    distances = data["distance"].to_numpy(dtype=float)
    genuine_mask = data["query_type"].to_numpy() == "genuine"
    forged_mask = data["query_type"].to_numpy() == "forged"
    impostor_mask = data["query_type"].to_numpy() == "impostor"

    unique_d = np.unique(distances)
    candidates = np.concatenate([
        [np.nextafter(unique_d[0], -np.inf)],
        (unique_d[:-1] + unique_d[1:]) / 2,
        [np.nextafter(unique_d[-1], np.inf)],
    ])

    best = None
    for thr in candidates:
        preds = (distances < thr).astype(int)
        gen_acc = float(np.mean(preds[genuine_mask] == 1))
        forg_far = float(np.mean(preds[forged_mask] == 1))
        imp_far = float(np.mean(preds[impostor_mask] == 1))
        if imp_far > TARGET_IMPOSTOR_FAR or forg_far > TARGET_FORGERY_FAR:
            continue
        neg_rej = float(np.mean(preds[~genuine_mask] == 0))
        bal_acc = (gen_acc + neg_rej) / 2.0
        score = (gen_acc, bal_acc, -max(imp_far, forg_far))
        if best is None or score > best["score"]:
            best = {
                "threshold": float(thr),
                "genuine_acceptance": gen_acc,
                "impostor_far": imp_far,
                "forgery_far": forg_far,
                "balanced_accuracy": bal_acc,
                "score": score,
            }
    return best


def main():
    print("=" * 60)
    print("WRITER-AWARE RESNET-18 TRAINING - VERSION 3")
    print("=" * 60)
    print("Device:", device)

    metadata, splits = load_metadata()
    train_writers = set(splits.loc[splits["split"] == "train", "writer_id"])
    val_writers = set(splits.loc[splits["split"] == "validation", "writer_id"])

    train_index = build_writer_index(metadata, train_writers)
    model = SiameseResNet(pretrained=True).to(device)

    optimizer = optim.AdamW([
        {"params": model.cnn.backbone.parameters(), "lr": BACKBONE_LR},
        {"params": model.cnn.head.parameters(), "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    rng = np.random.default_rng(SEED)
    best_score = None
    best_epoch = None
    epochs_no_improve = 0
    history = []
    best_val_df = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for _ in range(BATCHES_PER_EPOCH):
            imgs, wids, is_gen = sample_writer_batch(train_index, rng)
            optimizer.zero_grad()
            embs = model.cnn(imgs)
            loss = batch_hard_signature_loss(embs, wids, is_gen)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / BATCHES_PER_EPOCH

        val_df = build_enrollment_validation(model, metadata, val_writers)
        selected = select_enrollment_threshold(val_df)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | "
            f"val_gen_acc={selected['genuine_acceptance']*100:.2f}% | "
            f"imp_FAR={selected['impostor_far']*100:.2f}% | "
            f"forg_FAR={selected['forgery_far']*100:.2f}% | "
            f"bal_acc={selected['balanced_accuracy']*100:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "threshold": selected["threshold"],
            "genuine_acceptance": selected["genuine_acceptance"],
            "impostor_far": selected["impostor_far"],
            "forgery_far": selected["forgery_far"],
            "balanced_accuracy": selected["balanced_accuracy"],
        })

        if best_score is None or selected["score"] > best_score:
            best_score = selected["score"]
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_df = val_df.copy()

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "threshold": selected["threshold"],
                "scoring_method": "centroid_l2",
                "validation_genuine_acceptance": selected["genuine_acceptance"],
                "validation_impostor_far": selected["impostor_far"],
                "validation_forgery_far": selected["forgery_far"],
                "validation_balanced_accuracy": selected["balanced_accuracy"],
            }, MODEL_PATH)

            with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
                json.dump({
                    "threshold": selected["threshold"],
                    "scoring_method": "centroid_l2",
                    "enrollment_count": ENROLLMENT_COUNT,
                    "target_impostor_far": TARGET_IMPOSTOR_FAR,
                    "target_forgery_far": TARGET_FORGERY_FAR,
                    "validation_genuine_acceptance": selected["genuine_acceptance"],
                    "validation_impostor_far": selected["impostor_far"],
                    "validation_forgery_far": selected["forgery_far"],
                    "validation_balanced_accuracy": selected["balanced_accuracy"],
                    "best_epoch": epoch,
                }, f, indent=4)
            print(f"  -> Saved new best v3 checkpoint (epoch {epoch})")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= PATIENCE:
            print("Early stopping activated.")
            break

    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
    if best_val_df is not None:
        best_val_df.to_csv(VALIDATION_RESULTS_PATH, index=False)
    print(f"Training finished. Best epoch: {best_epoch}, best score: {best_score}")


if __name__ == "__main__":
    main()
