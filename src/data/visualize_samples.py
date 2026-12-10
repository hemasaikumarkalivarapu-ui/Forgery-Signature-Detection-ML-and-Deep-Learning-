import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Dataset paths
GENUINE_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_org"
FORGED_DIR = ROOT / "dataset/raw/CEDAR/signatures/full_forg"

# Select writer
writer_id = 1

# Select signature samples
signature_ids = [1, 2, 3, 4]

# Create visualization
fig, axes = plt.subplots(2, 4, figsize=(16, 7))

fig.suptitle(
    "CEDAR Dataset - Genuine vs Forged Signatures",
    fontsize=16
)

# Genuine signatures
for i, sig_id in enumerate(signature_ids):

    filename = f"original_{writer_id}_{sig_id}.png"
    image_path = GENUINE_DIR / filename

    image = Image.open(image_path).convert("RGB")

    axes[0, i].imshow(image)
    axes[0, i].set_title(f"Genuine {sig_id}")
    axes[0, i].axis("off")


# Forged signatures
for i, sig_id in enumerate(signature_ids):

    filename = f"forgeries_{writer_id}_{sig_id}.png"
    image_path = FORGED_DIR / filename

    image = Image.open(image_path).convert("RGB")

    axes[1, i].imshow(image)
    axes[1, i].set_title(f"Forged {sig_id}")
    axes[1, i].axis("off")


plt.tight_layout()

# Save visualization
output_path = ROOT / "reports/graphs/cedar_sample_signatures.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.show()

print("Visualization completed!")
print("Saved at:", output_path)