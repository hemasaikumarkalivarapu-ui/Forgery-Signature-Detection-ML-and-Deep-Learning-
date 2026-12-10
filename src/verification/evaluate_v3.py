import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.siamese_resnet import SiameseResNet
from src.training.train_writer_aware_v3 import (
    ENROLLMENT_COUNT,
    IMAGE_BATCH_SIZE,
    centroid_distance,
    eval_transform,
    load_metadata,
    writer_seed,
)

MODEL_PATH = ROOT / "models/writer_aware_siamese_model_v3.pth"
THRESHOLD_PATH = ROOT / "reports/writer_aware/decision_threshold_v3.json"
TEST_RESULTS_PATH = ROOT / "reports/writer_aware/test_enrollment_results_v3.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_v3_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
    model = SiameseResNet(pretrained=False).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def build_split_enrollment_df(model, metadata, split_writers):
    sub = metadata[metadata["writer_id"].isin(split_writers)].copy()
    paths = sub["image_path"].tolist()
    cache = {}
    with torch.no_grad():
        for start in range(0, len(paths), IMAGE_BATCH_SIZE):
            batch_paths = paths[start:start + IMAGE_BATCH_SIZE]
            imgs = torch.stack(
                [eval_transform(Image.open(p).convert("L")) for p in batch_paths]
            ).to(DEVICE)
            embs = model.cnn(imgs).cpu().numpy()
            for p, e in zip(batch_paths, embs):
                cache[str(p)] = e

    writer_sigs = {}
    for wid in sorted(sub["writer_id"].unique()):
        group = sub[sub["writer_id"] == wid]
        gen = sorted(group.loc[group["category"] == "genuine", "image_path"].tolist(), key=str)
        forg = sorted(group.loc[group["category"] == "forged", "image_path"].tolist(), key=str)
        rng = np.random.default_rng(writer_seed(wid))
        perm = rng.permutation(len(gen))
        writer_sigs[wid] = {
            "refs": [gen[i] for i in perm[:ENROLLMENT_COUNT]],
            "gen_q": [gen[i] for i in perm[ENROLLMENT_COUNT:]],
            "forg_q": forg,
        }

    records = []
    for cw, data in writer_sigs.items():
        refs = np.stack([cache[str(p)] for p in data["refs"]])
        for p in data["gen_q"]:
            records.append({
                "claimed_writer": cw,
                "actual_writer": cw,
                "query_type": "genuine",
                "distance": centroid_distance(cache[str(p)], refs),
                "label": 1,
            })
        for p in data["forg_q"]:
            records.append({
                "claimed_writer": cw,
                "actual_writer": cw,
                "query_type": "forged",
                "distance": centroid_distance(cache[str(p)], refs),
                "label": 0,
            })
        for aw, other in writer_sigs.items():
            if aw == cw:
                continue
            for p in other["gen_q"]:
                records.append({
                    "claimed_writer": cw,
                    "actual_writer": aw,
                    "query_type": "impostor",
                    "distance": centroid_distance(cache[str(p)], refs),
                    "label": 0,
                })
    return pd.DataFrame(records)


def report_metrics(df, threshold, split_name):
    labels = df["label"].to_numpy(dtype=int)
    dists = df["distance"].to_numpy(dtype=float)
    preds = (dists < threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    print(f"\n=== {split_name.upper()} RESULTS (threshold={threshold:.6f}) ===")
    print(f"Accuracy:          {accuracy_score(labels, preds) * 100:.2f}%")
    print(f"Balanced Accuracy: {balanced_accuracy_score(labels, preds) * 100:.2f}%")
    print(f"ROC-AUC:           {roc_auc_score(labels, -dists):.4f}")
    print(f"Overall FAR:       {fp / (fp + tn) * 100:.2f}%")
    print(f"Overall FRR:       {fn / (fn + tp) * 100:.2f}%")

    for qt, g in df.groupby("query_type"):
        gp = (g["distance"].to_numpy() < threshold).astype(int)
        err = np.mean(gp == 0) if qt == "genuine" else np.mean(gp == 1)
        print(
            f"  {qt:<9} | n={len(g):<4} | acc={(1 - err) * 100:6.2f}% | "
            f"err={err * 100:5.2f}% | mean_dist={g['distance'].mean():.4f}"
        )

    t_low, t_high = threshold * 0.85, threshold * 1.15
    auto_mask = (dists < t_low) | (dists > t_high)
    auto_preds = (dists[auto_mask] < t_low).astype(int)
    print(
        f"  3-Zone Triage [{t_low:.4f}, {t_high:.4f}]: "
        f"auto_handled={auto_mask.mean() * 100:.2f}%, "
        f"human_review={(~auto_mask).mean() * 100:.2f}%, "
        f"auto_acc={accuracy_score(labels[auto_mask], auto_preds) * 100:.2f}%"
    )
    return preds


def main():
    model, ckpt = load_v3_model()
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        threshold = json.load(f)["threshold"]
    print(f"Loaded V3 checkpoint (epoch={ckpt.get('epoch')}) on {DEVICE}")

    metadata, splits = load_metadata()
    for split_name in ["validation", "test"]:
        writers = set(splits.loc[splits["split"] == split_name, "writer_id"])
        df = build_split_enrollment_df(model, metadata, writers)
        preds = report_metrics(df, threshold, split_name)
        if split_name == "test":
            out = df.copy()
            out["prediction"] = preds
            out["decision"] = np.where(preds == 1, "MATCH", "REJECT")
            out.to_csv(TEST_RESULTS_PATH, index=False)
            print(f"\nSaved test results to: {TEST_RESULTS_PATH}")


if __name__ == "__main__":
    main()
