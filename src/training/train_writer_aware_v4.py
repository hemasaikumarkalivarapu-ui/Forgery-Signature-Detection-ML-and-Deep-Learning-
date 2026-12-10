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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from torchvision import transforms
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.siamese_resnet import SiameseResNet
from src.training.train_writer_aware_v3 import (
    ENROLLMENT_COUNT,
    IMAGE_BATCH_SIZE,
    TARGET_FORGERY_FAR,
    TARGET_IMPOSTOR_FAR,
    batch_hard_signature_loss,
    centroid_distance,
    eval_transform,
    load_metadata,
    select_enrollment_threshold,
    train_transform,
    writer_seed,
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/writer_aware"

MODEL_PATH = MODEL_DIR / "writer_aware_siamese_model_v4.pth"
THRESHOLD_PATH = REPORT_DIR / "decision_threshold_v4.json"
HISTORY_PATH = REPORT_DIR / "training_history_v4.csv"
VALIDATION_RESULTS_PATH = REPORT_DIR / "validation_enrollment_results_v4.csv"
TEST_RESULTS_PATH = REPORT_DIR / "test_enrollment_results_v4.csv"

EPOCHS = 30
PATIENCE = 10
BATCHES_PER_EPOCH = 30
WRITERS_PER_BATCH = 11
GENUINE_PER_WRITER = 8
FORGED_PER_WRITER = 8

BACKBONE_LR = 8e-5
HEAD_LR = 4e-4
WEIGHT_DECAY = 1e-4
SEED = 42
TTA_ANGLES = (0, -3, 3)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preload_images_ram(metadata):
    """Preload all processed grayscale images into RAM to eliminate disk I/O bottlenecks."""
    ram_cache = {}
    for p in metadata["image_path"].tolist():
        with Image.open(p) as im:
            ram_cache[str(p)] = im.convert("L").copy()
    print(f"Preloaded {len(ram_cache)} images into RAM.")
    return ram_cache


def build_writer_index(metadata, split_writers):
    index = {}
    sub = metadata[metadata["writer_id"].isin(split_writers)]
    for wid, group in sub.groupby("writer_id"):
        index[wid] = {
            "genuine": sorted(group.loc[group["category"] == "genuine", "image_path"].astype(str).tolist()),
            "forged": sorted(group.loc[group["category"] == "forged", "image_path"].astype(str).tolist()),
        }
    return index


def sample_writer_batch_ram(train_index, ram_cache, rng):
    writers = rng.choice(list(train_index.keys()), size=WRITERS_PER_BATCH, replace=False)
    imgs, writer_ids, is_genuine = [], [], []
    for w_idx, wid in enumerate(writers):
        gen_paths = rng.choice(train_index[wid]["genuine"], size=GENUINE_PER_WRITER, replace=False)
        forg_paths = rng.choice(train_index[wid]["forged"], size=FORGED_PER_WRITER, replace=False)
        for p in gen_paths:
            imgs.append(train_transform(ram_cache[str(p)]))
            writer_ids.append(w_idx)
            is_genuine.append(1)
        for p in forg_paths:
            imgs.append(train_transform(ram_cache[str(p)]))
            writer_ids.append(w_idx)
            is_genuine.append(0)
    return (
        torch.stack(imgs).to(device),
        torch.tensor(writer_ids, dtype=torch.long, device=device),
        torch.tensor(is_genuine, dtype=torch.bool, device=device),
    )


def extract_tta_embeddings(model, metadata, split_writers, ram_cache):
    """Extract L2-normalized embeddings averaged across TTA_ANGLES."""
    sub = metadata[metadata["writer_id"].isin(split_writers)].copy()
    paths = [str(p) for p in sub["image_path"].tolist()]
    cache = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(paths), IMAGE_BATCH_SIZE):
            bp = paths[start:start + IMAGE_BATCH_SIZE]
            acc_emb = None
            for angle in TTA_ANGLES:
                imgs = torch.stack([
                    eval_transform(
                        ram_cache[p] if angle == 0 else TF.rotate(ram_cache[p], angle, fill=255)
                    )
                    for p in bp
                ]).to(device)
                emb = model.cnn(imgs)
                acc_emb = emb if acc_emb is None else (acc_emb + emb)
            avg_emb = F.normalize(acc_emb / len(TTA_ANGLES), p=2, dim=1).cpu().numpy()
            for p, e in zip(bp, avg_emb):
                cache[p] = e
    return sub, cache


def build_enrollment_df(model, metadata, split_writers, ram_cache):
    sub, cache = extract_tta_embeddings(model, metadata, split_writers, ram_cache)
    writer_sigs = {}
    for wid in sorted(sub["writer_id"].unique()):
        group = sub[sub["writer_id"] == wid]
        gen = sorted(group.loc[group["category"] == "genuine", "image_path"].astype(str).tolist())
        forg = sorted(group.loc[group["category"] == "forged", "image_path"].astype(str).tolist())
        rng = np.random.default_rng(writer_seed(wid))
        perm = rng.permutation(len(gen))
        writer_sigs[wid] = {
            "refs": [gen[i] for i in perm[:ENROLLMENT_COUNT]],
            "gen_q": [gen[i] for i in perm[ENROLLMENT_COUNT:]],
            "forg_q": forg,
        }

    records = []
    for cw, data in writer_sigs.items():
        refs = np.stack([cache[p] for p in data["refs"]])
        for p in data["gen_q"]:
            records.append({
                "claimed_writer": cw, "actual_writer": cw, "query_type": "genuine",
                "distance": centroid_distance(cache[p], refs), "label": 1,
            })
        for p in data["forg_q"]:
            records.append({
                "claimed_writer": cw, "actual_writer": cw, "query_type": "forged",
                "distance": centroid_distance(cache[p], refs), "label": 0,
            })
        for aw, other in writer_sigs.items():
            if aw == cw:
                continue
            for p in other["gen_q"]:
                records.append({
                    "claimed_writer": cw, "actual_writer": aw, "query_type": "impostor",
                    "distance": centroid_distance(cache[p], refs), "label": 0,
                })
    return pd.DataFrame(records)


def evaluate_test_split(model, metadata, test_writers, ram_cache, threshold):
    df = build_enrollment_df(model, metadata, test_writers, ram_cache)
    labels = df["label"].to_numpy(dtype=int)
    dists = df["distance"].to_numpy(dtype=float)
    preds = (dists < threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    print(f"\n=== V4 TEST RESULTS (threshold={threshold:.6f}) ===")
    print(f"Accuracy:          {accuracy_score(labels, preds) * 100:.2f}%")
    print(f"Balanced Accuracy: {balanced_accuracy_score(labels, preds) * 100:.2f}%")
    print(f"ROC-AUC:           {roc_auc_score(labels, -dists):.4f}")
    print(f"Overall FAR:       {fp / (fp + tn) * 100:.2f}%")
    print(f"Overall FRR:       {fn / (fn + tp) * 100:.2f}%")
    for qt, g in df.groupby("query_type"):
        gp = (g["distance"].to_numpy() < threshold).astype(int)
        err = np.mean(gp == 0) if qt == "genuine" else np.mean(gp == 1)
        print(f"  {qt:<9} | n={len(g):<4} | acc={(1 - err) * 100:6.2f}% | err={err * 100:5.2f}% | mean_dist={g['distance'].mean():.4f}")

    t_low, t_high = threshold * 0.85, threshold * 1.15
    auto_mask = (dists < t_low) | (dists > t_high)
    auto_preds = (dists[auto_mask] < t_low).astype(int)
    print(
        f"  3-Zone Triage [{t_low:.4f}, {t_high:.4f}]: "
        f"auto_handled={auto_mask.mean() * 100:.2f}%, "
        f"human_review={(~auto_mask).mean() * 100:.2f}%, "
        f"auto_acc={accuracy_score(labels[auto_mask], auto_preds) * 100:.2f}%"
    )
    df["prediction"] = preds
    df["decision"] = np.where(preds == 1, "MATCH", "REJECT")
    df.to_csv(TEST_RESULTS_PATH, index=False)


def main():
    print("=" * 60)
    print("WRITER-AWARE RESNET-34 + RAM + TTA TRAINING - VERSION 4")
    print("=" * 60)
    print("Device:", device)

    metadata, splits = load_metadata()
    ram_cache = preload_images_ram(metadata)

    train_writers = set(splits.loc[splits["split"] == "train", "writer_id"])
    val_writers = set(splits.loc[splits["split"] == "validation", "writer_id"])
    test_writers = set(splits.loc[splits["split"] == "test", "writer_id"])

    train_index = build_writer_index(metadata, train_writers)
    model = SiameseResNet(pretrained=True, backbone_name="resnet34").to(device)

    optimizer = optim.AdamW([
        {"params": model.cnn.backbone.parameters(), "lr": BACKBONE_LR},
        {"params": model.cnn.head.parameters(), "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    rng = np.random.default_rng(SEED)
    best_score = None
    best_epoch = None
    best_threshold = None
    epochs_no_improve = 0
    history = []
    best_val_df = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for _ in range(BATCHES_PER_EPOCH):
            imgs, wids, is_gen = sample_writer_batch_ram(train_index, ram_cache, rng)
            optimizer.zero_grad()
            embs = model.cnn(imgs)
            loss = batch_hard_signature_loss(embs, wids, is_gen)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / BATCHES_PER_EPOCH

        val_df = build_enrollment_df(model, metadata, val_writers, ram_cache)
        selected = select_enrollment_threshold(val_df)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | "
            f"val_gen_acc={selected['genuine_acceptance']*100:.2f}% | "
            f"imp_FAR={selected['impostor_far']*100:.2f}% | "
            f"forg_FAR={selected['forgery_far']*100:.2f}% | "
            f"bal_acc={selected['balanced_accuracy']*100:.2f}%",
            flush=True,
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
            best_threshold = selected["threshold"]
            epochs_no_improve = 0
            best_val_df = val_df.copy()

            torch.save({
                "epoch": epoch,
                "backbone_name": "resnet34",
                "model_state_dict": model.state_dict(),
                "threshold": best_threshold,
                "scoring_method": "centroid_l2_tta",
                "validation_genuine_acceptance": selected["genuine_acceptance"],
                "validation_impostor_far": selected["impostor_far"],
                "validation_forgery_far": selected["forgery_far"],
                "validation_balanced_accuracy": selected["balanced_accuracy"],
            }, MODEL_PATH)

            with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
                json.dump({
                    "threshold": best_threshold,
                    "backbone_name": "resnet34",
                    "scoring_method": "centroid_l2_tta",
                    "tta_angles": list(TTA_ANGLES),
                    "enrollment_count": ENROLLMENT_COUNT,
                    "target_impostor_far": TARGET_IMPOSTOR_FAR,
                    "target_forgery_far": TARGET_FORGERY_FAR,
                    "validation_genuine_acceptance": selected["genuine_acceptance"],
                    "validation_impostor_far": selected["impostor_far"],
                    "validation_forgery_far": selected["forgery_far"],
                    "validation_balanced_accuracy": selected["balanced_accuracy"],
                    "best_epoch": epoch,
                }, f, indent=4)
            print(f"  -> Saved new best v4 checkpoint (epoch {epoch})", flush=True)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= PATIENCE:
            print("Early stopping activated.", flush=True)
            break

    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
    if best_val_df is not None:
        best_val_df.to_csv(VALIDATION_RESULTS_PATH, index=False)

    # Load best V4 checkpoint and evaluate on unseen test split
    best_ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    evaluate_test_split(model, metadata, test_writers, ram_cache, best_threshold)


if __name__ == "__main__":
    main()
