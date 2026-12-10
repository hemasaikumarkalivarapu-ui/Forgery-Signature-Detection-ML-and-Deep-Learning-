from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

PAIR_DIR = ROOT / "dataset/experimental/writer_aware_pairs"

BATCH_SIZE = 16
IMAGE_SIZE = 224


# -----------------------------------------
# IMAGE TRANSFORM
# -----------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


# -----------------------------------------
# WRITER-AWARE DATASET
# -----------------------------------------

class WriterAwareDataset(Dataset):

    def __init__(self, csv_path):

        self.csv_path = Path(csv_path)

        self.data = pd.read_csv(self.csv_path)

        required_columns = [
            "image1",
            "image2",
            "pair_label",
            "pair_type"
        ]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(
                    f"Missing column: {column}"
                )

        if not self.data["pair_label"].isin([0, 1]).all():
            raise ValueError("Invalid pair labels found.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image1_path = ROOT / row["image1"]
        image2_path = ROOT / row["image2"]

        # Load images
        image1 = Image.open(image1_path).convert("L")
        image2 = Image.open(image2_path).convert("L")

        # Apply transformations
        image1 = transform(image1)
        image2 = transform(image2)

        # Convert label to float tensor
        label = torch.tensor(
            float(row["pair_label"]),
            dtype=torch.float32
        )

        return image1, image2, label


# -----------------------------------------
# CREATE DATALOADERS
# -----------------------------------------

def create_writer_aware_dataloaders():

    train_dataset = WriterAwareDataset(
        PAIR_DIR / "train_pairs.csv"
    )

    validation_dataset = WriterAwareDataset(
        PAIR_DIR / "validation_pairs.csv"
    )

    test_dataset = WriterAwareDataset(
        PAIR_DIR / "test_pairs.csv"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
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

    return train_loader, validation_loader, test_loader