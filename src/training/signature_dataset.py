import pandas as pd
import torch

from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

PAIR_DIR = ROOT / "dataset/processed/pairs"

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
# SIAMESE DATASET CLASS
# ==========================================

class SignatureDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        required = [
            "image1",
            "image2",
            "pair_label"
        ]

        if not all(col in self.data.columns for col in required):
            raise ValueError("Invalid pair CSV columns")

        if not set(self.data["pair_label"].unique()).issubset({0, 1}):
            raise ValueError("Invalid pair labels")

        self.transform = transform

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

        image1 = self.transform(image1)

        image2 = self.transform(image2)

        label = torch.tensor(
            float(row["pair_label"]),
            dtype=torch.float32
        )

        return image1, image2, label


# ==========================================
# CREATE DATALOADERS
# ==========================================

def create_dataloaders():

    train_dataset = SignatureDataset(
        PAIR_DIR / "train_pairs.csv"
    )

    val_dataset = SignatureDataset(
        PAIR_DIR / "validation_pairs.csv"
    )

    test_dataset = SignatureDataset(
        PAIR_DIR / "test_pairs.csv"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


# ==========================================
# TEST DATA PIPELINE
# ==========================================

if __name__ == "__main__":

    print("\n========== DATASET LOADER TEST ==========")

    train_loader, val_loader, test_loader = create_dataloaders()

    print("\nDataset sizes:")

    print("Training:", len(train_loader.dataset))

    print("Validation:", len(val_loader.dataset))

    print("Testing:", len(test_loader.dataset))

    # Load one training batch

    image1, image2, labels = next(iter(train_loader))

    print("\nBATCH VERIFICATION")

    print("Image 1 shape:", image1.shape)

    print("Image 2 shape:", image2.shape)

    print("Labels shape:", labels.shape)

    print("Positive pairs:", (labels == 1).sum().item())

    print("Negative pairs:", (labels == 0).sum().item())

    print("\nCUDA AVAILABLE:", torch.cuda.is_available())

    print("\nDATASET LOADER WORKING SUCCESSFULLY!")